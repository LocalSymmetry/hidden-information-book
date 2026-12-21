# Part IV · How Neural Networks Learn Hidden Information

A reader gives two inputs the same answer. Are their features identical? Will more training help? Has the reader found an easier way to guess? Each explanation suggests a different experiment.

---

## Chapter 12 · What Neural Networks Learn First
### *Learning rates, a cubic target and the cost of an imperfect signal*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[EMPIRICAL]`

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

#### What sets the time scale?

The same calculation works when the columns of the feature matrix are correlated. Let $A$ map weights to predictions, with adjoint $A^*$ taking inner products with the features. On $n$ equally weighted rows, $A^*=A^\top/n$ when the weights use the ordinary Euclidean inner product. With $r=g-Aw$, the gradient of the loss is $-A^*r$, so

$$w^+=w+\eta A^*r,\qquad r^+=(I-\eta K)r,\qquad K=AA^*.$$

Choose an orthonormal eigenbasis of $K$. Each residual coefficient $r_j$ changes by a factor $1-\eta\lambda_j$. A positive eigenvalue gives decay when $0<\eta\lambda_j<2$. A zero eigenvalue leaves the initial error intact. In the limit of small steps with elapsed time $t$ equal to step count times $\eta$, we get **gradient flow**.

$$\dot r=-Kr,\qquad r_j(t)=r_j(0)e^{-\lambda_j t}.$$

<!-- FIG:learning_modes -->

For a positive rate, reducing the residual amplitude to a fraction $0<\epsilon<1$ takes $\log(1/\epsilon)/\lambda_j$. To reach one tenth takes about $0.23$ time units for $x$ and $230$ for $y$. The contribution to squared loss has then fallen to one hundredth of its original size.

This is the fixed-feature result `ACT.3b`. In Chapter 10 each normalized probe has unit mean square, and $C_\phi$ averages their outer products. Here the training operator **sums** the outer products of the scaled features. With probabilities $1000/1001$ and $1/1001$ for the unit probes $x$ and $y$, respectively, we have $K=10.01\,C_\phi$. A common scale changes the units of time. Scaling the two features differently changes which term we learn first.

**Try a change of units.** Replace $0.1y$ by $y$, reset both weights to zero and keep the step size. Which of the three errors changes its learning curve? What is the smallest attainable loss?

<!-- PROOF_START: Compare the new rates and the limiting loss -->
Only the rate for $y$ changes, from $0.01$ to $1$. The new residual coefficient after 1,000 steps is $0.999^{1000}\approx0.368$. Either feature scale lets the reader fit $x+y$ exactly. The residual $xy$ still has mean square one, so the minimum loss stays at $1/2$. Adding a third feature $xy$ would remove that last error.
<!-- PROOF_END -->

With trainable features, write $J_t$ for the Jacobian of predictions with respect to all trainable weights. The chain rule still gives $\dot r=-J_t J_t^*r$ for squared loss. Now the eigendirections themselves may move. To see how a new direction starts to grow, we can study a single gate.

#### How does a multiplier help a gate learn?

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

The linear multiplier can be differentiated at most once. Choosing which of the three derivatives hits it gives the factor of three.

$$\partial_*^3 B_{u,v}=3\alpha z^2\sigma''(v^\top X)+(u^\top X)z^3\sigma'''(v^\top X).$$

For the second term, integrate by parts once in the direction $u$. Differentiating $\sigma'''(v^\top X)$ contributes $h\sigma^{(4)}(v^\top X)$. Taking expectations gives the formula.
<!-- PROOF_END -->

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

In `PARITY-DYN-02` we took 600 projected gradient steps of size 0.01 in dimension 64, renormalizing after each step. Every gate started at $z_0=0.001$. The experiment used the population formula above, so randomness came from the starting vectors. A separate finite difference check gave curvature $-1.47355086$, within $7.6\times10^{-9}$ of the formula.

| Parent | Reached $z=0.1$ by time 6 | Median first crossing |
|---|---:|---:|
| Fixed, $\alpha=0.7$ | 128 of 128 | 3.16 |
| Fixed, $\alpha=0$ | 0 of 128 | None |
| Random, trained with the gate | 0 of 128 | None |

The last row changes what we train. The short run tells us how often a positive crossing occurred within this budget. It leaves open what a longer run or another loss would do.

#### What survives a chain of gates?

Suppose each stage can pass along only a fraction $\alpha_j$ of the incoming signal. Then $k-1$ transitions retain $\alpha_{\mathrm{eff}}=\prod_{j=1}^{k-1}\alpha_j$. This accumulated loss is called *fidelity debt*. Nine transitions at $1/2$ leave one part in 512.

For example, try to recover $xy$ from two noisy signs $xN_1,yN_2$. Suppose $N_1,N_2$ are independent signs, independent of the inputs, and each flips its input with probability $1/4$. Each has mean $1/2$. The product agrees with $xy$ when neither sign flips or when both flip, with probability $(3/4)^2+(1/4)^2=5/8$. Its correlation with $xy$ is $2(5/8)-1=1/4$, the product of the two mean signs. Shared noise would change this calculation. If the same sign flips both inputs, their product is always right.

For a mean estimated from $n$ independent samples of fixed variance $s^2$, the standard error is $s/\sqrt n$. To compensate for a signal 512 times smaller requires $512^2=262{,}144$ times as many samples. A second route carrying the original feature would invalidate the scalar model. A change in noise variance would change the sample calculation.

A different question is how many noisy statistical queries it takes to find an unknown Boolean parity. Lower bounds for the family of **all** parities need not apply at fixed degree $k$, where there are only $\binom{d}{k}$ candidate supports, polynomial in $d$.

In the sign example, learning $x$ quickly did nothing to slow down $y$. Their updates were independent. How could we tell if early success on one feature actually suppressed another?

#### Sources and contributions for Chapter 12

**What we contribute.** The chapter computes the Gaussian H₃ correlation of one SwiGLU unit, including the cross-overlap term. It uses the resulting curvature to predict a local escape time and compares it with the reported PARITY-DYN-02 runs.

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

> **Badges:** `[PROVED]` · `[EMPIRICAL]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-13)

#### Did the first feature hold the second one back?

At time $2.30$ a network has learned half of one pattern and only about $12\%$ of another. Remove the stronger pattern from the task and start over. When will the weaker one reach the same point?

In our first model it gets there at precisely the same time. In the second, an easy predictor can slow the other feature down. To tell the two cases apart, we need to see where the gradient comes from.

#### Two quadratic features that learn independently

Let $X_1,X_2$ be independent standard normal variables. The features $U_j=(X_j^2-1)/\sqrt2$ have mean zero and variance one. A teacher gives the answer $U_1+0.2U_2$. Our student predicts $c_1U_1+c_2U_2$, where $c_j=w_j^2$. Here $w_j$ is what we train. We will write $\alpha_j$ for the target coefficient, so $\alpha_1=1$ and $\alpha_2=0.2$.

Measure loss by one quarter of the mean squared error. This choice fixes the unit of time. Independence removes the cross term, giving

$$\mathcal L=\tfrac14\left[(w_1^2-\alpha_1)^2+(w_2^2-\alpha_2)^2\right].$$

Differentiating with respect to $w_j$ gives $\dot w_j=w_j(\alpha_j-w_j^2)$ under gradient flow. Applying the chain rule once more gives a scalar **Riccati equation** with a logistic solution. For $c_j(0)=c_0>0$ and $\alpha_j>0$,

$$\dot c_j=2c_j(\alpha_j-c_j),\qquad c_j(t)=\frac{\alpha_j c_0}{c_0+(\alpha_j-c_0)e^{-2\alpha_j t}}.$$

One way to solve it is to set $p=1/c_j$. Then $\dot p=2-2\alpha_jp$, the same linear decay as in Chapter 12 after subtracting $1/\alpha_j$. The other mode never enters the equation. Even a student trained on $0.2U_2$ alone follows exactly this curve for $c_2$.

It will help to write the weights as a matrix $W$. In this example $W=\operatorname{diag}(w_1,w_2)$, its Gram matrix is $C=W^\top W=\operatorname{diag}(c_1,c_2)$ and the teacher matrix is $D=\operatorname{diag}(1,0.2)$. A wider student with $C(0)=c_0I$ follows the same two curves.

<!-- PROOF_START: Why the same curves describe a wide quadratic network -->
For $X\sim\mathcal N(0,I_d)$ and symmetric $M$, put $Y_M=(X^\top M X-\operatorname{tr}M)/\sqrt2$. Rotate into an eigenbasis of $M$. The coordinates are again independent standard normals. Each squared coordinate has variance $3-1=2$, so $\mathbb E[Y_M^2]=\sum_j\lambda_j(M)^2=\|M\|_F^2$.

Take a positive semidefinite teacher $D$ and a student $C=W^\top W$, where each row of $W$ is a hidden unit's weight vector. Then $\mathcal L=\tfrac14\mathbb E[(Y_C-Y_D)^2]=\tfrac14\|C-D\|_F^2$. Since $dC=(dW)^\top W+W^\top(dW)$, the gradient is $W(C-D)$. Differentiating $W^\top W$ gives the matrix Riccati equation

$$\dot W=W(D-C),\qquad \dot C=DC+CD-2C^2.$$

If $C(0)=c_0I$, the flow stays diagonal in a fixed eigenbasis of $D$. Each diagonal entry satisfies the equation above with the corresponding teacher eigenvalue. This initialization requires at least $d$ rows in $W$ and exactly orthogonal columns of equal length. Random columns with this Gram matrix only **in expectation** need not give the same independent curves.
<!-- PROOF_END -->

#### How far apart are their halfway times?

Start both modes at $c_0=0.01$. For $c_0<\alpha_j/2$, setting $c_j=\alpha_j/2$ gives

$$T_j=\frac{1}{2\alpha_j}\log\frac{\alpha_j-c_0}{c_0}.$$

The first mode gets halfway at $T_1=\log(99)/2\approx2.30$. At that time $c_2=0.02331$, only $11.66\%$ of $0.2$. The second mode reaches its own halfway point at $T_2=\log(19)/0.4\approx7.36$. A checkpoint between these times can make the learner look selective.

The gap grows as we reduce $c_0$. At $T_1$, the exponential in the second curve is $(c_0/(\alpha_1-c_0))^{\alpha_2/\alpha_1}$. For fixed $0<\alpha_2<\alpha_1$ this term tends to zero more slowly than $c_0$. Keeping the leading term in the denominator gives

$$c_2(T_1)\sim\alpha_1^{\alpha_2/\alpha_1}c_0^{1-\alpha_2/\alpha_1}\quad(c_0\downarrow0).$$

As we reduce the starting scale, the second mode is smaller at this checkpoint. Yet in every run with $0<c_0<0.1$ it eventually reaches half its own target.

#### What changes the final answer?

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

#### When does a shortcut reduce the gradient?

Suppose a scanner leaves a mark $S$ on an image. The actual target $G$ can be learned from the tissue, but the mark already predicts much of it. In each hospital $e$ take $S,G$ to have mean zero, variance one and correlation $\rho_e$. Average hospitals with nonnegative weights $\omega_e$ summing to one, and write $\bar\rho=\sum_e\omega_e\rho_e$.

Consider a learner that predicts $aS+(1-b)G$. The coefficient $b$ measures how much of the target remains to be learned. This simple model lets us ask what would happen if the scanner coefficient were easy to fit. For each fixed $b$ the residual is $r=aS-bG$. Complete the square to get

$$\sum_e\omega_e\mathbb E_e[r^2]=(a-b\bar\rho)^2+b^2(1-\bar\rho^2).$$

At the best scanner coefficient $a=b\bar\rho$, the gradient of half the mean square with respect to $b$ is $b(1-\bar\rho^2)$. Without the scanner term it would be $b$. When $\bar\rho=0.99$, only $1.99\%$ of this gradient remains. If we refit $a$ continuously to its optimum, reducing $b$ by a given factor takes about 50 times as long. At $\bar\rho=1$ the observed data cannot distinguish the two routes. This time the competing predictor changes the learning signal itself.

#### Can the hospitals disagree usefully?

For two equally weighted hospitals with correlations $+0.995$ and $+0.85$, even changing the weights cannot make the average zero. But look at the slope of the loss in each hospital separately. Set

$$g_e=\frac{\mathbb E_e[Sr]}{\mathbb E_e[S^2]}=a-b\rho_e.$$

When $b$ is large, those slopes disagree. Penalizing the variance of the slopes gives

$$\mathcal J=\tfrac12\sum_e\omega_e\mathbb E_e[r^2]+\tfrac\lambda2\operatorname{Var}_\omega(g_e).$$

The common $a$ drops out of the variance, so the best $a$ is unchanged. The minimum over $a$ becomes $b^2 C_{\mathrm{env}}/2$, with

$$C_{\mathrm{env}}=1-\bar\rho^2+\lambda\operatorname{Var}_\omega(\rho_e).$$

Here $\bar\rho=0.9225$ and the variance is $0.0725^2$. Choosing $\lambda=0.8/0.0725^2$ raises the coefficient from about $0.149$ to $0.949$. If all hospitals have the same correlation, the penalty adds nothing. With nearly equal correlations a large $\lambda$ can amplify estimation noise and require a smaller step size.

For samples, divide $S_i$ by the positive sample second moment of $S$ in its own environment to obtain $P_i$. Then $g_e=n_e^{-1}\sum_{i\in e}P_i r_i$ has derivative one with respect to $a$ in every environment. The penalty cannot favor one value of $a$ merely because sample scales differ. The correlation formula holds exactly for samples centered and standardized within each environment.

**A synthetic test.** In `SHORTCUT-CAP-03B` the learner had to find an unknown unit vector $w_*$ in 24 dimensions, up to sign. Take $X\sim\mathcal N(0,I_{24})$. The clean target is $G=((w_*^\top X)^2-1)/\sqrt2$. We added an independent baseline term and noise to $G$. On each fold we subtracted a baseline prediction fitted on other folds. We fitted the following predictor to the resulting residuals.

$$aS+\frac{(w^\top X)^2-\|w\|^2}{\sqrt2}.$$

We used 3,072 observations at each training correlation above. All three fits started at $a=0$ with the same random $w$ of length $0.04$. The step sizes were $0.8$ for $a$ and $0.10$ for $w$. After 80 updates we compared predictions with the clean $G$ on 12,000 fresh examples where the shortcut correlation was $-0.999$.

| Training objective | Fitted shortcut coefficient $a$ | Mean squared error after the shift |
|---|---:|---:|
| Pooled least squares | 0.9184 | 3.7704 |
| Equal weight per environment | 0.9184 | 3.7704 |
| Equal weight plus agreement | 0.0050 | 0.000132 |

The first two objectives coincide because the samples are already balanced. The agreement fit reached an absolute cosine of $0.99999$ with the true direction. Its error was about 28,500 times smaller in this run. The calculation of $C_{\mathrm{env}}$ explains the incentive in a scalar model. Predicting that error ratio would also require modeling the search for $w_*$ and the training budget.

#### What if the test shares the shortcut?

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

> **Badges:** `[PROVED]` · `[EMPIRICAL]` · `[COUNTEREXAMPLE]` · `[FAILED GATE]`

[Sources and contributions](#sources-and-contributions-for-chapter-14)

#### The answer disappeared. Did the distinction?

A student writes a 7. Yesterday the network answered **seven**. Today it answers **odd**. If we ask whether the mark was a 1 or a 7, can the network still tell us?

Read the answer the model volunteers. Then keep its hidden state and fit a different reader. Finally, change the input while holding everything else fixed and follow the distinction through every route to the answer. The first experiment measures behavior, the second measures access, and the third can locate a loss.

The experiments in this chapter ask successively more of a hidden state. Choose a test by the claim you want to make.

| Question | Test |
|---|---|
| Can a new reader still name the digit? | [Fit it to the old scores.](#a-handwriting-experiment-with-a-failed-prediction) |
| Will that result hold for a new writer? | [Check which observations are independent.](#checking-the-evidence) |
| Can we teach a new task and protect some old answers? | [Preserve the odds inside a group.](#change-one-answer-and-keep-the-others) |
| Does an intermediate result travel to a different problem? | [Exchange one step of a lookup.](https://localsymmetry.github.io/hidden-information-book/ch14.html#can-we-read-a-decoder-s-intermediate-answer) |
| Can we move one fact without moving another? | [Give the donor a conflicting second fact.](#can-we-change-one-fact) |
| Do the same neurons explain and change a prediction? | [Compare recomputation with replay.](#can-the-same-neurons-explain-and-move-an-answer) |
| Did the model change its choice or just its spelling? | [Score each letter with and without a leading space.](#where-was-the-letter) |

##### Two features and a switch

Let $u,v$ be independent fair signs. The original log-odds are $1.2u+v$. Training now rewards $1.2u$. An encoder that sends $(u,v)$ to a reader with weights $(1.2,0)$ gives the same answer as an encoder that sends $(u,0)$ to a reader with weights $(1.2,1)$. Only the first can answer our old question about $v$.

**Why can training look like pruning?** For a positive target distribution $q$ and positive model probabilities $p$, the excess population log loss of supervised fine-tuning (SFT) is $D_{\mathrm{KL}}(q\Vert p)=\sum_iq_i\log(q_i/p_i)$. An idealized model of reinforcement learning from human feedback (RLHF) uses a positive reference policy $p_0$, reward $r$ and penalty $\beta>0$. Its objective and optimizer on the probability simplex are

$$J(p)=\sum_i p_i r_i-\beta D_{\mathrm{KL}}(p\Vert p_0),\qquad q_i=\frac{p_{0i}e^{r_i/\beta}}{\sum_j p_{0j}e^{r_j/\beta}}.$$

Substitute $\log q_i$ to obtain $J(q)-J(p)=\beta D_{\mathrm{KL}}(p\Vert q)$. Choosing $r_i=\beta\log(q_i/p_{0i})$ makes the unrestricted optima coincide. Notice the order of the arguments in the two divergences.

A relative penalty of $5\beta$ cuts one answer's odds against another by a factor of about 148. An answer can virtually vanish from ordinary samples without any requirement to delete a weight. A reward favoring a rare answer can increase diversity. The comparison holds for distributions over a specified outcome set. Real feedback pipelines add reward estimation, sampling and optimization effects. See [Rafailov et al., equations 4 and 5](https://arxiv.org/abs/2305.18290).

##### A prediction you can test before training

Make the encoder emit $av$ and the reader multiply by $b$. The new log-odds are $1.2u+abv$. Start two copies at $a=b=1$. In one, train the encoder four times more slowly than the reader. In the other, exchange the rates. **At which update will the predictions first differ?**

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

##### A handwriting experiment with a failed prediction

We trained a 64-input network with 32 tanh units and ten digit logits. Then we distributed 98% of each training target uniformly over the five digits of the correct parity and the rest over the other five. In the frozen condition we updated only the output layer. To ask what survived, we fitted a fresh linear reader with an intercept to reproduce the old training logits from the adapted hidden states. No test labels entered that fit.

| Method | Parity accuracy | Parity log loss in nats | Raw digit accuracy | Digit accuracy after refit |
|---|---:|---:|---:|---:|
| Original model, group probabilities by parity | 98.91% | 0.030 | 97.82% | No refit |
| Full SFT | 91.29% | 0.207 | 36.35% | 78.64% |
| SFT with frozen hidden layer | 92.46% | 0.199 | 27.05% | 97.82% |

We predicted at least $80\%$ median digit recovery after full tuning. Only two of ten seeds reached it. The old head itself scored $17.76\%$ on the changed hidden states. Refitting recovered much of the gap. The frozen model gave the worst raw digit answers and the best recovery among the adapted models. Ranking hidden damage by the visible answer would have reversed the conclusion.

**What if we only need parity?** Add up the original probabilities of the odd digits. That costs no training. Even smoothing the grouped probabilities toward the prescribed target gave $98.91\%$ parity accuracy and $0.048$ nats. A requirement to hide within-parity preferences would call for a separate output rule, such as distributing each group mass uniformly.

These are medians over ten starts on one shared image split, 1,200 training and 597 test examples. No exact image occurred on both sides. Writer independence was not established. The experiment re-splits [scikit-learn's copy](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) of the [UCI handwritten digits](https://doi.org/10.24432/C50P49) by Alpaydin and Kaynak. It measures supervised adaptation in a small network. The RLHF discussion above is a mathematical comparison. [Run the experiment and inspect its controls](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs).

##### What does a failed reader rule out?

For $x\in\{-2,-1,1,2\}$, the state $(1,x^3)$ is invertible in $x$. Fit an affine function of $x^3$ to predict $x$ by least squares. Symmetry gives intercept zero. The slope is $\sum x^4/\sum x^6=34/130$. The minimum **total** squared error is $10-34^2/130=72/65$. A cube-root reader has zero error. Moving the linear reader to an earlier layer that stores $x$ would also solve the task.

To establish erasure of a bit on a finite deterministic domain, we can check that both values produce identical states for every fixed context at a **complete cut**. That means including every route to later computation, even skip connections, cached states and any input the model can read again.

### Checking the evidence

The handwriting test used 597 images. How many different writers produced them? Did any also supply training images? To measure performance on new writers, keep each writer’s images together and give the test its own writers.

#### Are fifteen pairs fifteen trials?

Six independent people give fifteen pair comparisons. Suppose their observed ranks are $(2,1,4,3,5,6)$ against a fixed ascending order. Thirteen pairs agree. At a one-sided 1% cutoff, would you reject random ordering?

<!-- PROOF_START: Count the permutations before choosing a test -->
Treating the pairs as independent fair trials would give a binomial tail of $(1+15+105)/2^{15}\approx0.00369$. But each person appears in five pairs. Under a null in which all six ranks are exchangeable, count permutations with at most two inversions instead.

One order has no inversions. Five have one inversion, one for each adjacent swap. For exactly two inversions, build the order by inserting the numbers from smallest to largest. Inserting one number two places back gives four choices, 3 through 6. Inserting two numbers one place back gives $\binom52=10$ choices. Thus there are $1+5+4+10=20$ qualifying orders out of $6!=720$. The one-sided probability is $0.02778$. At 1% the permutation test does not reject.
<!-- PROOF_END -->

There is a related error in splitting data. In `REL-PARENT-06`, each customer was assigned a random sign and each transaction inherited it. A lookup table memorized the sign for every customer seen in training and predicted zero for new customers. Splitting by transaction put $97.54\%$ of test rows in the first category. The squared errors were zero for a known customer and one for a new customer. Their mean was $0.0246$. With all test customers new, it was $1$. The first split answered a different question.

#### What if the explanation is too small?

Let $Z\sim\mathcal N(0,I_d)$ and let the signal be $Y=(\|Z\|^2-d)/\sqrt{2d}$. The $d$ terms in this sum are independent and each has variance $1/d$. Rotating the coordinates leaves the law and the target unchanged. A centered quadratic predictor $Z^\top BZ-\operatorname{tr} B$ with $B$ symmetric of rank $r$ uses just $r$ directions in an eigenbasis of $B$. The remaining $d-r$ contributions are independent of what it sees. Its mean squared error is at least $1-r/d$, attained by keeping the centered contribution of the first $r$ coordinates. Problem 4.4 gives the matrix calculation.

At $d=40$ the best rank-two quadratic can explain only $5\%$ of the signal variance. In `NEURAL-DISTILL-04` the full quadratic fit reached a centered $R^2$ of $0.9974$ on the clean signal after a change of environment. Its rank-two approximation reached $0.0478$. Requiring a short formula before testing the full model would have discarded most of what the model found.

#### What did the software count?

In a GGUF calibration test the log showed 4,096 input tokens in eight windows of 512 tokens each. The scoring program `llama-perplexity` counted 255 predictions per window, giving $8\times255=2{,}040$ positions. The reported top-choice agreements of $88.088\%$ and $89.265\%$ correspond to $1797/2040$ and $1821/2040$. About twenty scores lie in the upper 1% of this sample. For uncertainty, use the independent sampling unit. Eight windows from one document do not give eight independent documents.

A second example involved a three-way intervention in four layers of `Qwen/Qwen3.8-27B` (`EXT-13`). The intended change was about $0.004$ per element at one token. Near 1 the upward spacing of adjacent BF16 values is $0.0078125$. Even with **no perturbation**, the reported norm of the difference between two computations of a $104\times5120$ suffix was $0.677$. A change in reduction order is one possible source of the discrepancy. See [PyTorch's numerical accuracy notes](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html).

Recomputing the measured layers in FP32 while reusing the same BF16 prefix changed the numerical control called `Gate 3` from about $1.34$ to $0.0030$ on `M_9` and $0.0015$ on `M_8`. The reported interaction fell from $1.34$ to $8.3\times10^{-6}$. The BF16 result alone therefore gives no reliable estimate of the interaction. These older calibration and precision examples are project reports. The book does not include the per-run traces. Problem 4.3 lets you check the arithmetic independently.

#### How do we test a feature we searched for?

Suppose we tried hundreds of features to find one that orders pairs correctly. Reusing those pairs for a confidence interval would ignore the search. Instead, split by the unit that must be new at deployment. Use one group for discovery and a separate holdout for confirmation in several environments. Reserve a shifted population for a final utility check. Decide in advance how to form pairs, treat ties and score failures.

During discovery, fit preprocessing with the same care as the predictor. For whitening, estimate a training mean $\hat\mu$ and covariance $\widehat\Sigma$. Transform each input with $\widehat\Sigma^{-1/2}(X-\hat\mu)$ on the supported directions. A covariance eigenvalue of $0.0001$ would multiply deviations by 100. Choose any regularization for small eigenvalues inside the training folds. Leave the mean, scales and selected directions fixed for later data.

A useful statistic asks what two measurements share after accounting for a baseline $B$. Let $Y$ be the target and $A$ the proposed probe. Fit $F(B)$ to predict $Y$ and $H(B)$ to predict $A$. Compute $(Y-F(B))(A-H(B))$ on rows withheld from both fits. Repeating this operation with each fold held out is called *cross-fitting*.

<!-- PROOF_START: Why subtract two fitted means? -->
Write $f_0=\mathbb E[Y\mid B]$ and $h_0=\mathbb E[A\mid B]$. Conditional on the fitted functions, use an independent evaluation row. Expand the product after adding and subtracting the true means.

$$\mathbb E[(Y-F)(A-H)]-\mathbb E[(Y-f_0)(A-h_0)]=\mathbb E[(F-f_0)(H-h_0)].$$

The two cross terms vanish because each true residual has conditional mean zero given $B$. By Cauchy–Schwarz the absolute bias is at most $\|F-f_0\|_2\|H-h_0\|_2$. Both errors enter as a product. Cross-fitting addresses dependence on the fitted means. It does not create independent writers or hospitals.
<!-- PROOF_END -->

Before looking at confirmation outcomes, freeze the candidates, including any full models whose simpler approximations might fail. Conditional on discovery, the confirmation tests now address a fixed list. Allocate the error budget across the claims you will test on these new data.

The project uses four checks, called Gates I through IV. They concern predictive evidence. The numerical control in the BF16 example is a separate test.

| Check | Question | What to compare |
|---|---|---|
| I. Novelty | Can the candidate distinguish cases the baseline treats alike? | Pair cases with equal $B$. Any common term $f_0(B)$ cancels in the difference. |
| II. Concordance | Does the candidate point the right way? | Compare signs of predicted and observed differences. Require the adjusted lower confidence bound on agreement to exceed one half. |
| III. Stability | Does the result travel across the confirmation environments? | Compare the direction of the effect in each environment under a prespecified rule. |
| IV. Shifted utility | Is the improvement large enough to use? | Apply the fixed utility rule to an untouched shifted population. |

For independent Bernoulli trials with a common success probability, Gate II can use a one-sided Clopper–Pearson limit. With $Q$ candidates and one such claim per candidate, a simple Bonferroni rule uses tail probability $\alpha/Q$ to keep the chance of any false rejection at most $\alpha$. For overlapping pairs use an analysis justified by the sampling design, such as the rank permutation test above.

When comparing two predictors on the same independent examples, report wins, losses and ties. A sign test uses the direction of each nonzero difference. A Wilcoxon signed-rank test also uses the ranks of the absolute differences and assumes symmetry under its usual null. Name the test so a reader can reconstruct the comparison. Once results have suggested a change, use fresh data to confirm it.

**Can a prediction point the right way and still make things worse?** Suppose the observed difference is $+1$. A baseline predicts zero. A new model predicts $+3$. The new model gets the sign right but doubles the absolute error. A rule that rewards smaller error would count this as a loss.

For the quadratic experiment, compare the lower confidence limits for agreement in each confirmation environment with the interval for utility after the shift. The project used a threshold of $0.50$ for the utility lower limit.

| Candidate | Agreement, environment 1 | Agreement, environment 2 | Shifted utility interval |
|---|---:|---:|---:|
| Full quadratic | 0.9352 | 0.9396 | $[0.8774,0.9085]$ |
| Rank two | 0.5439 | 0.5352 | $[0.4950,0.5453]$ |

The full model passed all four checks. The rank-two model passed the first three. Its utility interval straddles $0.50$, so the shifted test leaves open whether the model helps.

The project report lists 51 of 51 exact checks passed and 46 of 46 empirical predictions met. Its 37 candidates in three environments had three metrics with two endpoints each, $37\times3\times3\times2=666$ Clopper–Pearson bounds. At a tail allocation of $0.00005$ per valid endpoint, the chance of missing coverage on any endpoint is at most $0.0333$ by the union bound. None of the 18 null candidates passed all four checks. Those 18 outcomes describe these simulations. They cannot certify a general false-positive rate.

### Change one answer and keep the others

Suppose your handwriting model must now answer a question about the paper. **Did the writer use a lot of ink?** You still want to ask if a mark looks more like a 1 or a 7.

With room for a second output we could keep the original digit reader. Suppose we have to reuse its ten outputs. Let their total probability on odd digits mean *high ink*. Within the odd group, keep the old odds of 1 against 7, 1 against 9, and every other pair. Do the same within the even group. Which comparisons have we given up?

##### What one extra number buys

Let $b_i>0$ be the original probability of answer $i$. Split answers into disjoint groups $g$, with old masses $B_g=\sum_{i\in g}b_i$. Give a new reader the job of predicting positive group masses $s_g$ summing to one. Leave the old conditional reader frozen. Return

$$p_i=s_g\,b_i/B_g,\qquad i\in g.$$

Dividing two entries cancels the new reader. Conversely, preserving every pair of odds in a group forces the probabilities to be proportional to the original ones, and their sum fixes the factor. This is the unique solution. It is a neural implementation of [Jeffrey conditioning](https://www.cambridge.org/core/books/abs/probability-and-the-art-of-judgment/conditioning-kinematics-and-exchangeability-1988/E06836F98796C52E0F49B0CB20868840). In logits, subtract the old group log-sum-exp and add $\log s_g$. Protect the whole path producing the old conditional scores. Freezing its last matrix while changing its input can still change the odds.

**Try four probabilities.** Start with $(0.54,0.06,0.36,0.04)$, grouped in consecutive pairs. Both winners have odds of nine to one. Give the first group mass $0.2$ and the second $0.8$. Will the old overall winner survive?

<!-- PROOF_START: Calculate the new probabilities -->
The two conditional distributions are both $(0.9,0.1)$. The new probabilities are $(0.18,0.02,0.72,0.08)$. Both within-group winners survive, but the third answer replaces the first as the overall winner.
<!-- PROOF_END -->

**Can you recover the original digit?** With the new ten probabilities alone, the old odd mass could have been 0.1 or 0.9. Either choice gives the same output if the two old conditional distributions and new gate are held fixed. Saving the old odd mass $B$ resolves that ambiguity. Divide each new group by its sum and multiply by $B$ or $1-B$. You recover the entire original distribution without knowing the true parity. This costs one real scalar per example for two groups, or you can recompute it if the old path remains available. Ten new probabilities plus one saved number take the same eleven slots as keeping the old ten probabilities and a separate ink output. Near zero, preserve log probabilities before rounding. A rounded zero can destroy this inverse.

##### Which part does training reward?

For a gold answer $i$ in group $g$, the log loss splits exactly.

$$-\log p_i=-\log s_g-\log p(i\mid g).$$

A system can get much better at putting its probability on the four offered answer letters without getting better at choosing among them. Log both terms. In a feedback ablation, subtract the terms **on the same prompts**. They can move in opposite directions.

If SFT sees only the group label, the first term leaves the conditional split unspecified. Giving every member the same target probability adds a second instruction to flatten the split. A target that copies the old conditionals gives a different instruction. The ideal KL-regularized policy above with reference $b$ and a reward constant within each group preserves those conditionals exactly. Its exponential multiplier cancels in every within-group ratio. But a group can become so rare that sampling almost never shows its answers.

**Which outcomes are grouped?** A reward on complete answers can reverse the first token. Suppose the reference begins with A or B with probabilities 0.6 and 0.4. Success probabilities after those tokens are 0.1 and 0.9. Multiply the reference weight of every successful completion by four and leave failures alone. The unnormalized first-token masses become $0.6(0.9+4\cdot0.1)=0.78$ and $0.4(0.1+4\cdot0.9)=1.48$. B wins. The odds between any two successful *complete answers* are unchanged. A claim about token probabilities needs the conditional expected multiplier after each prefix.

##### The gate missed its target

We reused the ten digit fits and the same 1,200 training and 597 test images. High ink means a sum of raw pixel values above the training median of 313. In the test set 293 images qualify. The direct pixel rule is perfect by definition. The experiment asks what a reader can learn at a particular layer.

The gate has 32 weights and a bias. It predicts high ink from the frozen hidden layer. We trained it for 150 updates with a target of 0.98 for high ink and 0.02 otherwise. The ten-output controls used the same total target mass per group. A uniform target divides it by five. The teacher target uses the old conditional probabilities.

| Median across starts | Ink accuracy | Old winners kept | Digit given parity | Digit overall |
|---|---:|---:|---:|---:|
| Original model | 44.39% | 100% | 98.83% | 97.82% |
| Full SFT, uniform target | 62.73% | 42.00% | 46.15% | 32.91% |
| Train only the head, uniform target | 54.52% | 28.35% | 36.60% | 18.09% |
| Train only the head, teacher target | 55.53% | 89.20% | 97.32% | 66.92% |
| Learned gate, frozen conditionals | 61.81% | 100% | 98.83% | 51.01% |
| Same gate, uniform conditionals | 61.81% | 0% | 0% | 0% |

Each image contributes **two** old winner comparisons, one in each group. Digit given parity supplies the true parity to the evaluator. Overall accuracy supplies no hint. Ties fail the strict winner tests, explaining the last row. The last two models have identical ink probabilities and ink log loss of 0.652 nats. The 51.01% overall score shows why retaining both conditional winners is only part of the job.

We predicted at least 75% ink accuracy and a gap of at most three percentage points behind full tuning. We met only the second condition, so the joint prediction failed. Adding a learned shift to the original odd logits also protected every conditional winner, but scored only 46.57% on ink. That reader had to work against the old parity odds.

**Follow-up after the miss.** We kept the gate training schedule and changed which features it could read. Centering uses training means only.

| Gate input | Ink accuracy |
|---|---:|
| Centered hidden units, 32 inputs | 63.74% |
| Same units duplicated, 64 inputs | 63.82% |
| Fixed random projection of centered pixels, 32 inputs | 88.44% |
| Scaled pixels without centering, 64 inputs | 70.18% |
| Centered pixels, 64 inputs | 98.49% |

Compare the last two rows. With a bias, subtracting a fixed mean changes neither the available affine functions nor the information in the pixels. The jump from 70.18% to 98.49% shows how much fitting can depend on coordinates under a fixed training budget. A poor result from a reader alone cannot certify erasure.

The original hidden gate reached 63.65% after ten times as many steps. Its 150-step score of 61.81% exceeded the median 52.44% expected if we shuffled ink labels within each true digit on the test set. A gate given just the standardized pixel sum reached 100%. On the follow-up fits, saving one old group mass restored every original digit decision. The largest absolute probability error was below $10^{-14}$.

The centered pixel reader has direct access to the measurements that define the label. The raw and centered pixel fits do not depend on the digit initialization, so each counts as a single fit. These follow-ups reuse one split. They leave open whether another reader could recover the ink level from the hidden units. [Reproduce the experiment](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/conditional_digits.py).

#### How much loss buys a change of rank?

Return to $q=(0.54,0.06,0.36,0.04)$ in consecutive pairs. Each winner has odds of nine to one. **Which winner is cheaper to dislodge?** The second. The same conditional gap is easier to overturn in a group with less mass. We can calculate exactly how much easier.

Here $q$ is any positive comparison distribution on a finite answer set, and $p$ is the new distribution. Write $D$ for KL divergence in nats. To translate the calculation into excess training loss, use the supervised target for $q$ in $D(q\Vert p)$, or the optimal tilted policy for $q$ in $\beta D(p\Vert q)$. Using the old model for $q$ instead measures change from that model.

For one group and one rival, the forward calculation is the mode-estimation boundary in [Jain et al., Appendix D](https://proceedings.mlr.press/v151/anand-jain22a/anand-jain22a.pdf#page=25). Here we ask how far several ranks can move at once, and in either direction of KL.

> **Theorem 14.1 · The cost of losing a rank.** Select disjoint groups of answers. In each selected group, let $a$ be its unique winner under $q$. Specify how many other entries $k$ must reach or exceed $p_a$, with $1\le k<|g|$. The value of $k$ can differ by group. Minimize over positive distributions satisfying all these demands.
>
> Sort each group's rivals from largest to smallest under $q$. Pool the winner with rival $k$. Visit rivals $k-1,k-2,\ldots,1$ in that order. Add a rival if its original probability lies below the current pool mean, recompute the mean and continue. Otherwise stop. Compute the pools separately for the two directions.
>
> For $D(q\Vert p)$ use the arithmetic mean $A_C$ in each pool $C$. For $D(p\Vert q)$ use the geometric mean $H_C$. The exact minima are
>
> $$\min_p D(q\Vert p)=\sum_C\sum_{i\in C}q_i\log(q_i/A_C),$$
> $$\min_p D(p\Vert q)=-\log Z,$$
> where $Z$ replaces each pool’s original mass by its size times its geometric mean,
> $$Z=1-\sum_C\left(\sum_{i\in C}q_i-|C|H_C\right).$$
>
> Replace each pooled entry by its mean and leave every other entry alone. In the geometric case divide **all** entries by the same $Z$. These distributions attain the bounds.

**First place.** With $k=1$ only the winner $a$ and runner-up $b$ enter the pool. In the first group of our four-answer example the arithmetic solution replaces $(0.54,0.06)$ by $(0.30,0.30)$. Its forward cost is $0.54\log(1.8)+0.06\log(0.2)\approx0.221$ nats. The second group costs only $0.147$ nats. Losing both strict leads costs the sum, about $0.368$ nats.

In the reverse direction the contribution of a pair to $1-Z$ is $(\sqrt{q_a}-\sqrt{q_b})^2$. In the opening example these contributions are 0.24 and 0.16. For both winners to lose their strict lead costs at least $-\log(0.60)\approx0.511$ nats in the reverse direction. Adding two separately normalized costs would give the wrong answer. [Chapter 17](https://localsymmetry.github.io/hidden-information-book/ch17.html#when-can-a-lower-kl-hide-a-wrong-answer) uses the forward case to explain how a model with better average fidelity can lose multiple-choice accuracy.

**A budget for lost winners.** To lose a strict lead in at least $m$ groups, choose the $m$ cheapest arithmetic costs in the forward direction. In the reverse direction choose the $m$ smallest deficits, add them, subtract from one and take the negative logarithm. This works because every group contributes a nonnegative amount and the final function increases with the total deficit. The two directions need not select the same groups.

**Try a deeper rank.** For $q=(9,4,1)/14$, require both rivals to catch the winner. The arithmetic mean of 9 and 1 is 5, so 4 joins the pool. The optimum is uniform. The geometric mean is 3, so 4 stays outside. Normalizing gives $(3,4,3)/10$. The first answer ties for last. If both rivals must strictly beat it, move an arbitrarily small mass from the first to the last. The same cost is then an infimum.

<!-- PROOF_START: Why the recipe is optimal -->

**Proof of Theorem 14.1.**

**Choose the rivals.** If $q_i\ge q_j$ for two rivals but $p_i<p_j$, exchange their new probabilities. The forward loss falls by $(q_i-q_j)\log(p_j/p_i)$ and the reverse loss by $(p_j-p_i)\log(q_i/q_j)$. Both are nonnegative. This rearrangement leaves the number catching the winner unchanged. Thus it suffices to impose $p_i\ge p_a$ on the first $k$ rivals.

**Check feasibility.** Work with $q_i$ for the arithmetic calculation and $\log q_i$ for the geometric one. Each newly admitted rival lies below the old mean but at least as high as the previously admitted rivals. The new mean stays above them all. On stopping, the remaining required rivals are already at or above the mean. Rescaling everything by the same positive number preserves all comparisons.

**Check optimality.** Call the constructed distribution $p^*$. Both objectives are convex in $p$ since their second derivatives along coordinate $i$ are $q_i/p_i^2$ and $1/p_i$. It is enough to show that the gradient at $p^*$ has nonnegative dot product with $p-p^*$ for every feasible $p$ with the chosen rivals. We may subtract any constant from all gradient entries since both distributions sum to one.

Subtract $-1$ for the forward direction and $1-\log Z$ for the reverse. Outside the pools the remaining weights vanish. Inside each pool they are $w_i=1-q_i/A_C$ or $w_i=\log(H_C/q_i)$. They sum to zero and are nonnegative on the pooled rivals. Since $p^*$ ties everyone in that pool,

$$\sum_{i\in C}w_i(p_i-p_i^*)=\sum_{i\in C\setminus\{a\}}w_i(p_i-p_a)\ge0.$$

This proves optimality. Substitution gives the forward sum directly. For the reverse loss the log ratios in each pool have a common $-\log Z$ term and a remainder with zero sum weighted by equal fitted probabilities. Only $-\log Z$ survives. $\square$

**What if we already measured the group masses?** Include unselected groups in the partition and keep their entries unchanged before normalization. Let $Q$ be the group masses under $q$, and let $W$ be the group masses of the normalized geometric solution. If the measured positive group masses $s$ are required, add $D(Q\Vert s)$ to the forward minimum or $D(s\Vert W)$ to the reverse minimum. Rescale the corresponding optimizer group by group to have masses $s$. Within each group the same inequalities hold and the gradient only needs to be checked against changes summing to zero there. Equivalently, split KL into its group term and its conditional terms as in the log-loss calculation above.

<!-- PROOF_END -->

These are sharp bounds for one unrestricted distribution. A network sharing parameters across prompts can pay more. An average loss over prompts cannot certify every prompt separately. Ties count here even when a program would return the old answer by its tie rule.

The pooling argument is related to [order-restricted estimation](https://doi.org/10.1080/01621459.1972.10481216). For one group covering all labels and $k=1$, compare the order-one limit of the Rényi bound in [Li et al., Lemma 1](https://proceedings.neurips.cc/paper_files/paper/2019/file/335cd1b90bfa4ee70b39d08a4ae0cf2d-Paper.pdf). [Try both directions on your own distribution](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/rank_cost.py).

#### Does the model prefer the answer or its seat?

Ask for $2+3$. The options are 4, 5 and 6. The first set of scores is $(6,-4,-2)$, so **4 wins**. Move the first option to the end. Now the scores for 5, 6 and 4 are $(8,-8,0)$, so **5 wins**. The first position won both times.

Put the second scores back in the original **answer** order before comparing anything. We get $x=(6,-4,-2)$ and $y=(0,8,-8)$. Their average $(3,2,-5)$ still selects 4. We have a second measurement. What exactly did it reveal?

The identification step is a [connected block design](https://webspace.maths.qmul.ac.uk/p.j.cameron/design/encyc/topics/bd.pdf#page=4). Remove the mean from each presentation and join every answer to each position it occupies. A cyclic shift makes one connected cycle. The question we pursue is how much error reaches a specified pair of answers.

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

##### When reward encourages a position effect

[Zeng et al., §4.1.2](https://openreview.net/notes/edits/attachment?id=VJ78wIm5pm&name=pdf) use this binary cancellation in pairwise ranking. For two options, write the logit advantage of the correct answer in the two orders as $s+b$ and $s-b$. A strict win in both requires $s>|b|$. An order-averaged win requires only $s>0$. A change from $(s,b)=(1,2)$ to $(1,0)$ repairs the first measure while leaving the second unchanged.

Let $p$ and $q$ be the two probabilities of choosing correctly, obtained by applying the logistic function to these margins. For two independent choices use the reward

$$R_w=(1-w)(p+q)/2+wpq,\qquad 0\le w\le 1$$

in expectation. Here $w$ is the share of reward placed on the pair. The first term pays for each success. The second pays for getting both right. With $t=e^s$ and $D=1+2t\cosh b+t^2$, substitution gives $R_w=((1-w)t\cosh b+t^2)/D$. Differentiating at fixed $s$ gives

$$\frac{\partial R_w}{\partial b} =\frac{t\sinh b}{D^2}\left[(1-w)-(1+w)t^2\right].$$

If the content margin is negative, the ordinary mean reward can rise as the model leans harder on a position. It rescues one of two likely mistakes. Giving half the weight to joint success moves the threshold from $0$ to $-\log(3)/2$. Below that new threshold the incentive still exists. Pure joint reward favors smaller $|b|$ for every finite margin and nonzero $b$.

This derivative isolates one reward term with the content margin held fixed. A KL penalty and shared network weights can change the training direction. Even a large increase in strict wins cannot establish that the network learned mathematics or pruned neurons. Record both margins, then test on new problems in a different format. [Run the arithmetic](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/cyclic_readout.py).

### Can we read a decoder's intermediate answer?

Start with D and look it up twice. The first table sends D to E. The second sends E to C. You ask the model only for the final answer. **Did it use E?**

Make four versions of the problem. In the other first table D goes to F. The second table can change too. Here is the first group in our test set.

| First lookup | Second table 0 | Second table 1 |
|---|---|---|
| D becomes E | G | C |
| D becomes F | D | F |

[Try the recorded decoder swaps](https://localsymmetry.github.io/hidden-information-book/labs/decoder-bridge.html) for all 64 groups.

Use the top right problem as the recipient and the bottom left as the donor. Move the donor's proposed intermediate state into the recipient. If the state carries F and the recipient still runs its own second lookup, the new answer is **F**. Copying the donor's answer gives D. Keeping the original gives C. Mixing the tables the other way gives G.

This is an interchange intervention. A decoder-only transformer can revisit earlier tokens through attention. The residual vector at the last position is one possible carrier. The earlier keys and values are another. Patching that vector tests a particular route through the network. A successful linear probe by itself would only establish that a reader could extract information.

##### An attention head with a testable job

Give the decoder two marked table spans. In span $t$, retain the contextual key $h_i$ at every occurrence of a letter, including both sides of every arrow. Let $v_i$ be the visible letter there. Learn one query $w_s$ for each possible input letter $s$. Use the same queries in every span.

$$P_t(s,y)=\sum_{i:v_i=y}\frac{\exp(w_s^\top h_i)}{\sum_{j\text{ in span }t}\exp(w_s^\top h_j)}.$$

Both sums run over eligible letter positions in that span. Starting from a one-hot row $e_x$, predict with $e_x P_1 P_2$. The intermediate row $e_x P_1$ is available for inspection, substitution or reuse. The input $x$ enters this head only after the tables have been encoded. The second table's keys may still contain information about the first table because the encoder is causal.

For a fixed start, swap two first-table keys while the visible letters $u,v$ stay in their original slots. Their attention weights $a,b$ trade places. The change in the final distribution is exactly

$$(a-b)\big(P_2(v,\cdot)-P_2(u,\cdot)\big).$$

This separates two reasons an intervention can fail. The first reader may give both slots the same weight. The next reader may give both letters the same consequence. Test the two factors separately.

##### How much room does the message need?

Fix the tables. Suppose every one of $n$ starts has a different correct destination. Number the destinations by their correct starts. A message with $r$ possible symbols has an encoder $H$ with $n$ rows and $r$ columns and a reader $R$ with $r$ rows and $n$ columns. Each row is a probability distribution. All dependence on the start must go through the message.

> **Theorem 14.3 · A nearly exact finite message.** With uniform starts the mean correct probability is at most $\min(1,r/n)$. Suppose $r=n$ and every diagonal entry of $HR$ is at least $1-\varepsilon$, with $0\le\varepsilon<1/2$. There is a permutation $\pi$ of the symbols such that, for every $i$,
>
> $$R_{\pi(i),i}\ge1-\varepsilon,\qquad H_{i,\pi(i)}\ge1-\frac{\varepsilon}{1-\varepsilon}.$$
>
> The encoder bound is sharp for every $n\ge2$.

<!-- PROOF_START: Why near-perfect answers force a code -->
Summing over starts gives $\sum_i (HR)_{ii}=\sum_m\sum_i H_{im}R_{mi}\le\sum_m\sum_i R_{mi}=r$. For the second assertion each diagonal entry is a weighted average of a column of $R$. Choose a row $\pi(i)$ attaining at least $1-\varepsilon$. A probability row cannot put more than half its mass on two different answers. The chosen rows are therefore distinct and exhaust all $n$ symbols.

Every other row puts at most $\varepsilon$ on answer $i$. Thus $1-\varepsilon\le H_{i,\pi(i)}+(1-H_{i,\pi(i)})\varepsilon$. Rearranging proves the claim.

For sharpness put $a=\varepsilon/(1-\varepsilon)$ and use

$$H=\begin{pmatrix}1-a&a\\0&1\end{pmatrix},\qquad R=\begin{pmatrix}1&0\\\varepsilon&1-\varepsilon\end{pmatrix}.$$

Both diagonal entries of the product equal $1-\varepsilon$. Append identity blocks for larger alphabets.
<!-- PROOF_END -->

The bound concerns a sampled message or a linear mixture of the reader rows. A nonlinear decoder can read more than $r$ distinct real vectors of length $r$. A residual bypass can also carry the start. Even when the theorem applies, the permutation can depend on the tables. To give the symbols stable meanings across contexts, test the crossed examples.

##### What happened on a frozen decoder?

We used [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) with eight possible answer letters. We trained 20,480 query parameters on 256 random table pairs with all eight starts per pair. Supervision contained only the final answers. Keys came from block 8. We supplied the alphabet, table boundaries, start and order of operations. We withheld the role of each letter occurrence and the intermediate answers.

The main test contained 64 fresh groups of four prompts, each with distinct final answers. The four prompts in a group are related. We resampled whole groups for uncertainty.

| Method | Correct out of 256 |
|---|---:|
| Frozen decoder, direct completion | 41 |
| Frozen decoder, generated intermediate in the same context | 59 |
| Same number of learned query weights, both spans pooled at each step | 91 |
| Separate chat call for each table, carrying the chosen letter, follow-up | 177 |
| Learned queries with one span per step | 256 |
| Exact lookup with the given schema | 256 |

The learned head had 197 more correct answers than the same-context two-step completion, a difference of 77.0 percentage points. Its paired 95% bootstrap interval was 71.5 to 82.4 points. Against the separate-chat control in a follow-up, the difference was 30.9 points (23.4 to 38.7). These intervals condition on one fitted head. Only the learned readers received task training. A parser is the simplest solution for clean tables.

**Did the native state transfer?** We selected block 30 from five candidates on 32 separate groups. A last-position transplant produced the desired crossed answer on 40 of 256 prompts, below our planned $60\%$ threshold. Replaying the unchanged state through the cache changed six predictions. Repeating the experiment with identical full-forward shapes reproduced every unpatched prediction and still gave 40 crossed answers.

How many of those 40 were actual changes? Keep the crossed target fixed and count both directions of change in the full-forward comparison.

| Before the transplant | Target after | Other answer after | Total |
|---|---:|---:|---:|
| Crossed target | 23 | 7 | 30 |
| Other answer | 17 | 209 | 226 |
| Total | 40 | 216 | 256 |

The intervention gained 17 matches and lost seven. Counting final matches alone would include 23 that were already there. The corresponding single-prompt chat intervention gave 39 crossed answers. With so few correct original pairs, these results give little evidence about how successful native computations work.

**Did the designed state transfer?** All 256 crossed answers were correct. Exchanging the relevant first-table key with the key at the next letter's output slot redirected all 256 answers as predicted. An irrelevant exchange preserved all 256.

Across all eight starts in each of the 256 fixed contexts, the reported smallest probability of the correct final answer was about $0.9482$. Theorem 14.3 then puts the lower bound on internal symbol mass near $1-0.0518/0.9482\approx0.9454$. The lab displays the conservative value $0.9453$. We checked the symbols against the actual intermediate letters. They agreed in all 2,048 cases.

In a separate test, we took the encoder’s top letter and merged adjacent pairs of letters into four symbols. The reader also chose its top answer. The rows of $H$ and $R$ now contain only zeros and ones, so the mean correct probability in Theorem 14.3 is exactly the fraction of correct choices. We got 1,024 of 2,048, attaining the $r/n=4/8$ ceiling.

**What broke?** The same head solved 64 of 64 four-map trials. On a follow-up it solved 62 of 64 handoffs written as “A handed the parcel to B” and only 7 when the same events were written as “B received the parcel from A.” Transposing each table and normalizing its rows restored 56 of 64 when told the orientation. The key at a token can encode earlier words. If a destination comes first, its key cannot yet see the source that follows.

**Can examples tell us the direction?** In a fresh test we allowed each of the two rounds to run either way. We chose among the four possibilities by the likelihood of the final answers on three demonstrations. The fourth example used fresh tables with the same language convention. With “handed” and “received,” the score rose from 47 to 117 out of 128. With “sent” and “got,” it rose from 49 to 116 out of 128. This repair uses more examples and assumes the orientation stays fixed within each episode.

[Inspect the study, controls and checks](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/decoder_bridge). This pilot tests a structured readout on generated tasks. It leaves open whether a model can learn the spans, alphabet and order from ordinary prose.

#### Can we change one fact?

Take two lines of text.

> Box 1: A
>
> Box 2: A

The donor says B in both boxes. We want its **first** letter and the original **second** letter. A clean prompt containing B and A gets three answers right on our frozen decoder. Box 1 contains B. Box 2 contains A. The letters differ.

Can we make the decoder answer the same way by copying positions of its memory? In 32 of the 128 possible edits it reported **B** for Box 1 and **A** for Box 2. In all 128 it said **Yes** when asked if the letters matched.

[Try every edit in the two-box lab.](https://localsymmetry.github.io/hidden-information-book/labs/two-boxes.html) Start with the newline selected. Each question begins from the same edited memory, so the model never sees its answers to the other two questions.

##### What counts as a piece of memory?

The model was Qwen3-4B in chat mode with thinking disabled. We cached the text through the last letter. At each chosen token position we copied the donor's keys and values across all layers. Then we appended a question. We compared the first-token scores for A through D, or for Yes and No. The reference was a fresh run with the desired pair of letters.

In this experiment, *first* and *second* refer to display order. In the reverse order the first line describes Box 2. On all 16 clean pairs in both display orders, the model made all 96 choices correctly. We predicted that copying the first-written letter's position would transfer that letter in at least 80% of edits. It did so in **0 of 96**. Copying the last-written letter's position worked in **96 of 96**. In this second case the last letter is all that differs in the prefix, so this is also a replay check. Li's earlier work on prefill describes how later positions can retain the old information after an edit.

##### Measure the whole interaction

There were seven positions from the first letter through the second. They held a letter, a newline, the word Box, a space, a box number, a colon and a letter. Give each position a binary switch. A switch set to one takes that position from the donor. Each question now has a seven-way table of answers for each prompt pair.

For discovery we displayed Box 1 first and changed its letter cyclically, A to B, B to C, C to D, D to A. We tried every combination of switches on all 16 pairs. The newline alone determined the first letter choice. The last position determined the comparison choice. Both switches together were the unique smallest edit that got all three questions right for every pair.

We froze the newline and last-position edit (mask 66) before changing the other letter in the donor. The target kept the original second letter throughout. There are $16 \times 2 \times 3=96$ ways to choose the original pair, the display order and a different first letter. Discovery used 16, leaving 80. Allow three different donor letters in the second position as well and we have $96 \times 3=288$ conflicts. These counts reuse the same prompts.

| Donor condition | Edits | First letter right | Second letter preserved | Comparison right | All three |
|---|---:|---:|---:|---:|---:|
| Same second letter, discovery | 16 | 16 | 16 | 16 | 16 |
| Same second letter, other orders or shifts | 80 | 80 | 80 | 80 | 80 |
| Different second letter | 288 | 288 | 0 | 144 | 0 |

In the last row the edit always returned the donor's second letter. Agreement between donor and recipient had made a destructive edit look selective.

**How much depends on the choice of positions?** We also tested copying the first letter and the newline (mask 3). On the 80 matched edits it recovered both letters 76 times and all three answers 40 times. On the 288 conflicts it recovered both letters 276 times and all three answers 144 times. The zero in the table belongs to mask 66.

Could a better choice of positions rescue every pair? In the second complete grid, we advanced **both** donor letters by one and tried every subset again. Eight of 16 pairs had no successful subset, even if an oracle could choose a different one for every pair. Copying just the newline recovered both letters on all 16 pairs. The joint shift preserves equality, so every edit gave the original comparison. Why exactly eight failures? Mark the pairs for which changing the first letter ought to change the comparison.

<!-- FIG:box_grid -->

Write the original letters as $a,b$ and the new first letter as $c$. The target flips the comparison in four cases with $a=b$ and four with $c=b$. These sets are disjoint because $a\ne c$. Comparing the reported letters outside the decoder repairs all eight failures for the newline edit.

Across the two grids, a short rule reproduces every top choice. Let $a,b$ be the original letters, $c,d$ the donor letters, $u$ the newline switch and $v$ the last-position switch. The first choice selects $a$ or $c$ by $u$. The second selects $b$ or $d$ by $v$. The comparison selects “$a=b$” or “$c=d$” by $v$. Check that against [all 12,288 recorded choices](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/boundary). How far does this rule travel? The four failures of mask 3 to preserve the second letter in the matched confirmation all occurred in the reverse order. The rule describes these two grids of choices only.

The distinction matters when we design a network. If we transfer a fact, which derived answers must we recompute? [Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#which-facts-can-we-move-separately) turns this question into a rank calculation for a specified class of linear edits.

#### What does the signal carry?

The first notebook says *A is red, B is blue*. We ask for A. The second says *A is gold, B is green*. We ask for B. We take a small part of the second computation and give it to the first.

**Which color would you predict if only the address moved?** Write down an answer before changing the table.

| What the edit replaces | Table used | Address used | Predicted color |
|---|---|---|---|
| Nothing | First | A | Red |
| Address | First | B | Blue |
| Table | Second | A | Gold |
| Both | Second | B | Green |

A blue response fits moving the address. A green response has two explanations even here. Copying just the chosen answer would give the same color as replacing the table and address together. We need a further question to tell them apart.

Goodfire's Shilov and colleagues found seven neurons involved in copying. They measured the effect of keeping subsets of those neurons. That gives us a particular group to try. We used these four predictions on a different model. Testing this particular Llama group remains open. In a real model compare each edit with all four ordinary runs. If the model gives two ordinary runs the same distribution, that example cannot separate those two explanations.

Try an earlier cut too. Store the edited notebook **before** revealing the question. Ask for A, for B and for an unrelated fact in separate continuations from that same state. A faithful edit must give the right changes and leave the right things alone. Ma and colleagues already use later questions to find reusable interfaces. We will use the set of questions to ask when the evidence forces a particular conclusion.

##### How many questions separate the explanations?

For each proposed explanation, write one row of predicted answers to the available questions. A **separating question** for two rows is a column where they differ. Mark those columns for each pair of rows. The smallest fixed set of questions that hits every marked set is called a minimum hitting set. If up to $t$ answers can be wrong, every pair must differ in at least $2t+1$ chosen columns. Otherwise one can split their differing columns into two groups of size at most $t$, leaving a possible observation within $t$ errors of either row. In the other direction the triangle inequality rules this out. This is [Theorem 5.1](https://localsymmetry.github.io/hidden-information-book/ch05.html) with questions as measurements. If up to $s$ chosen answers can also be missing, require $2t+s+1$ differences.

[Try four questions in the switchboard lab.](https://localsymmetry.github.io/hidden-information-book/labs/probes.html) Imagine two switches in series. Each permutes three tracks numbered 0, 1 and 2. Call the permutations $A$ and $B$. We control the starting track $s$ and can insert a bridge $b$ between the switches. We see only the final track $B b A(s)$.

| Bridge | Start | Distinct answer lists so far |
|---|---:|---:|
| Straight | 0 | 3 |
| Straight | 1 | 6 |
| Swap 0 and 1 | 0 | 18 |
| Swap 1 and 2 | 1 | 36 |

The first two answers determine the whole permutation $Q=BA$. For each remaining answer, apply $Q^{-1}$ to the track we saw. That tells us what $A^{-1}bA$ does at one point. A swap of two out of three tracks is determined by its action on a single point, even when that point stays still. The fixed point of the first conjugated swap is the track that $A$ sends to 2. The fixed point of the second is the track it sends to 0. The third track is forced. Now $B=QA^{-1}$. Three questions could never distinguish 36 pairs because $3^3=27$.

##### What makes a code travel?

Put six switches on a ring. Each performs one of the six permutations of three tracks. A writer sees every switch and stores one of six symbols at each site. Only afterwards do we choose two neighbors, in order, to play the roles of $A$ and $B$. A single reader gets their two symbols and must give the four answers from the table above. We call this ordered list the *transcript*. No switch names, positions, original input or other memory reach it. Could the writer and reader agree on a private convention for each pair of neighbors?

> **Theorem 14.4 · A shared code from overlapping questions.** Take an alphabet of $n\ge 2$ values and exactly $n$ available code symbols per site. Each ordered value pair has its own fixed, distinct target transcript. A deterministic reader sees only the two selected codes in order. The codes are fixed before the query. Suppose we can sample a path of two edges in one world, with the same stored codes throughout, so that each edge together with its world has the evaluation law and the three consecutive true values are jointly uniform on $n^3$ triples. Let $e$ be the probability of any error in an edge's transcript.
>
> If $e<1/n^2$, there is one permutation $g$ from values to symbols. On **every** symbol pair $(g(a),g(b))$ the reader gives the transcript for $(a,b)$. Some sites may still be written incorrectly.

<!-- PROOF_START: Why the middle switch must mean the same thing twice -->
Every target occurs with probability $1/n^2$. Missing even one costs too much. The reader has just $n^2$ possible inputs, so it is a bijection onto the target transcripts. Write $(u(a,b),v(a,b))$ for the input that yields the transcript for $(a,b)$.

Take the consecutive values $A,B,C$ on the sampled path. Whenever both answers are correct, the same stored middle symbol satisfies $v(A,B)=u(B,C)$. The probability of disagreement is at most $2e$.

Condition on $B=b$. The two symbols are independent. If $v(\cdot,b)$ varies, even its most frequent output occurs at most $n-1$ times among $n$ possibilities. Disagreement conditional on this $b$ is at least $1/n$. And there cannot be just one varying slice. By bijectivity every second symbol occurs exactly $n$ times in the full table. Constant slices each consume a multiple of $n$ occurrences, leaving a final slice that must itself be constant. Thus any variation costs at least $2/n^2$ overall, a contradiction.

The same proof applies to $u(b,\cdot)$. If the two constant values for one $b$ differ, this costs $1/n\ge 2/n^2$. Hence they agree for every $b$. Call that common value $g(b)$. Bijectivity makes $g$ a permutation.
<!-- PROOF_END -->

The strict inequality matters. Use correct codes and change the reader's answer at exactly one input to a transcript it already gives elsewhere. The error is $1/n^2$. A full transformer can also escape the theorem by reading a position, another cache slot or a real number carrying more than $n$ possible values.

**A prediction on new data.** On the six-switch ring, sample a random neighbor in either direction, independently of the stored values. For the path in the theorem keep walking in the same direction. Once the reader is identified, mark the switches with incorrect codes. A pair fails precisely when it touches a mark. On *any* new distribution of worlds, the error on uniform pairs two steps apart is at most $4/3$ times the error on uniform neighbors **on those same worlds**.

<!-- PROOF_START: Counting pairs touched by a mark -->
For $0<k<6$ marks in $t$ circular runs there are $k+t$ failed neighbor edges. At distance two at most $\min(2k,6)$ edges fail. This gives the claim for $k=1,2,4,5$ and for $k=3$ with at least two runs. Three consecutive marks contain a distance-two edge, so at most five such edges fail, against four neighbor failures. Zero and six are immediate. Two adjacent marks attain the factor $4/3$. Both orientations double every count. Average the pointwise bound over worlds.
<!-- PROOF_END -->

What if we train with just one partner per switch? For each matched pair, exchange the symbols if both belong to a fixed set of two symbols. The reader undoes the same exchange. Every familiar pair is correct. For independent uniform values a local label is right $17/18$ of the time. Yet take two switches from different pairs whose true values are the two distinct special symbols. The reader can succeed only if **both** old partners supplied the opposite special value. That happens with probability $1/36$.

##### What can no question settle?

Here are two different circuits that agree on every question. For ordinary examples let $U=T=V=a$ with $a$ a sign. A question supplies a second sign $q$. Each circuit has a branch $D$ that is always zero in ordinary use.

$$D_A=U-V,\quad Y_A=q(T+D_A),\qquad D_B=T-V,\quad Y_B=q(U+D_B).$$

Even if we replace any or all of the three stored signs, both answers equal $q(T+U-V)$. No adaptive sequence of replacements and questions at this cut can identify the circuit. Equal histories give the same next observation by substitution. With equal prior odds a forced guess is right half the time.

Now flip $U$, hold the **internal branch** $D$ at zero and ask with $q=1$. Circuit A gives $a$. Circuit B gives $-a$. We gained access to one more place to intervene. The question became answerable.

This separates three claims a feature description can blur. We can read a fact, use an edit to change an answer, or show which route an ordinary computation takes. Each needs its own evidence. The [twelve probes and their controls](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Probes.md) include a harder version where every small set of coordinates even has the right distribution after the misleading edit.

### Can the same neurons explain and move an answer?

The prompt lists O and M. We ask for entry 2. The model answers M. A second prompt lists H and N and asks for entry 1. The same model answers H. If a group of neurons explains the M, what happens when we give it the values it had while answering H?

**It still answers M.** The group consisted of 66 neurons across layers 21 through 28 in Qwen3-4B. At the last prompt position we tried three edits, leaving the rest of the model running. The table shows $D_{\mathrm{KL}}(p_{\mathrm{original}}\Vert p_{\mathrm{edited}})$ over the full vocabulary. Smaller values mean a closer match.

| What ran inside those layers | KL in nats | Required by the community test |
|---|---:|---:|
| Everything except the 66 neurons | 1.139 | At least 0.7 |
| Only the 66 MLP neurons, each computing its new value | 0.019 | At most 0.2 |
| No MLP neurons | 9.317 | At least 0.7 |

Now silence the same surrounding neurons but force all 66 survivors to the **original M run's own recorded values**. KL jumps to 1.031. Even the top token changes. We had allowed the later neurons to respond to the earlier edits. Playing back a recording took that freedom away. When we leave the surrounding neurons active and write the H run's values, KL is only 0.00061 and M stays on top.

Only two of 1,024 copying prompts produced any passing interval for the original communities. We tried the replay on all nine passing intervals, several of which overlap. With the rest of the model active, switching both the table and the question moved the answer in zero of the nine. The nine intervals share just two inputs. We cannot use them to estimate how often this happens across a model.

**The distinction can be exact.** Suppose two neurons both hold a sign $x$ and the reader also has access to $x$ through another path. Let $s$ be their average. One reader uses $s$. Another uses $x|s|$. When we zero any subset of the neurons, the two readers agree. When both neurons receive the opposite sign, the first reader changes its answer and the second keeps its answer. The [construction and proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/community/Transfer.md) give the logits and show that both readers pass the three numerical tests.

**How did our alternatives fare?** We adapted Shilov and colleagues' procedure to a smaller study. We kept each group's size in each layer fixed and tried choosing its members again, using either positive contributions to the original prediction or contribution magnitudes. On 1,536 new WikiText excerpts from 50 articles, we gave all three methods the same 2,542 eligible prompt and group pairs. These pairs covered 619 excerpts. We counted an excerpt once at each width if any group passed. All 1,536 stayed in the denominator.

| Expanded search, twelve groups per method | At least one layer | At least four | At least twelve |
|---|---:|---:|---:|
| Original community method adapted to Qwen | 4 | 3 | 1 |
| Signed reselection | 6 | 4 | 0 |
| Absolute reselection | 6 | 4 | 0 |

Two extra prompts amount to $100(2/1536)\approx0.13$ percentage points. Our decision rule required simultaneous lower bounds above one percentage point against both alternatives. Even the observed difference fell short. When each method chose its own eligible pairs, the signed method covered 13 prompts and tried nearly four times as many pairs as the original. With just the paper's six clustering resolutions, all three methods scored zero under both the paper's one-hit screen and the released code's two-hit screen. Our model, discovery sample and layer range differ from Goodfire's. The [experiment and records](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/community) separate these results from a test of their particular Llama neurons.

**Try this on a circuit you find.** Take its strongest passing interval. Let its surviving neurons compute. Then replay their recorded values. Then supply a different answer's values with the rest of the model active. Write down three predictions before running the edits. The first test asks whether the group can do the work in a changed network. The last asks whether you can move the answer with it.

#### Where was the letter?

Giving the 66 neurons the values from the H prompt left the answer at M. What happens if we give them **the same values on every prompt**?

Consider card 9011611 from the Qwen3-4B experiment.

```text
Card 9011611
Drawer 1 holds K.
Drawer 3 holds X.
Drawer 2 holds H.
Drawer 4 holds Z.
Read drawer 1. Answer with just its capital letter.
```

Change the last line to ask for drawer 2. The answer should change from K to H. Could the model still do that if all 66 numbers stayed fixed?

At the last prompt position we silenced the other MLP coordinates in layers 21 through 28, just before the down projections. We held 65 of the survivors constant and gave the last one, coordinate 138 of layer 28, either of two values. Attention, the residual stream and other positions remained available.

<!-- EXPLORE:drawers -->

Compare the two settings for each drawer. The mark **␠** stands for a space. At −2.5 the model gives a space followed by the right letter in a single token. At +2.5 it gives the bare letter. A grader that demands exactly K or H counts two repairs. A grader that ignores initial spaces counts none.

For either setting the 66 numbers are identical on the two prompts. The outputs differ. Somewhere else in the computation, a difference between the two requests must still be getting through. The original activations were free to vary. Could we predict the letter from them?

##### What happens on the other cards?

We fitted a linear classifier to the 66 unedited activations from one question format and tested it on another, then reversed the roles. On displays containing both candidate letters, it picked the right one **175 times in 256**. We also gave the model another prompt's values while keeping its other neurons active. The donor letter won **0 of 2,048** swaps between opposite answers. A different set of 128 coordinates produced 459 donor wins in that test. The second set was selected for transfer and covered more layers. This comparison cannot isolate the effects of the selection method, size or layer range.

Now silence the surrounding neurons again. On a fresh set of 512 prompts we required the correct top token **and** KL divergence from the original distribution of at most 0.2 nats. Silencing all the MLP coordinates in the interval left 6 successes. Writing one fixed recording selected on earlier data raised that to **147**, covering 23 different letters.

The space on the card suggests a simpler check. On a separate sample of 512 prompts, how much of the change survives if we accept the same letter with a space?

| How we score the first token | −2.5 | +2.5 |
|---|---:|---:|
| Require the bare letter | 143 | 369 |
| Trim whitespace from the winning token | 400 | 369 |
| Sum the probabilities of each letter's spellings, then compare the 26 letters | 480 | 488 |

The first two rows grade the **same predictions**. A gain of 226 becomes a loss of 31. Of the 226 new bare-letter hits, 210 were already right after trimming. The last row asks which letter wins if we restrict the choice to capitals and combine spellings before choosing.

Why might the last two rules disagree? Suppose K and ␠K each have probability $0.30$ and H has $0.40$. Trimming the winning token gives H. Summing letter probabilities gives K. The order in which we group and choose matters, just as it did for the digit and ink outputs.

We also tried keeping the other 65 numbers at **each prompt's own values**. We predicted that letting coordinate 138 recompute under suppression would improve the trimmed score compared with replaying its original value. It fell from 459 to 401, even as exact hits rose from 5 to 401. Among the 26 letters the count went from 501 to 502. In a separate 512-prompt test with the surrounding network intact, setting that coordinate to either fixed value changed no top choices.

[Try the recorded drawer experiment](https://localsymmetry.github.io/hidden-information-book/labs/feature-role.html). Compare K and H as you change the request. Then leave the request alone and change the coordinate. How much probability goes to the bare letter H?

##### How many answers can a recording leave undecided?

Try this version on paper. Each row is a prompt. A tick means that substituting that column's recording lets the model answer the row correctly.

| Required letter | Recording 1 | Recording 2 | Recording 3 |
|---|:---:|:---:|:---:|
| K, first prompt | ✓ | | |
| K, second prompt | | ✓ | |
| H, first prompt | ✓ | | |
| H, second prompt | | | ✓ |

Give the first K and the first H recording 1. Both succeed. Someone who sees only the recording has to guess between them. Can you do as well on the other two rows?

<!-- PROOF_START: Try sharing recording 2 -->

Give recording 2 to both remaining rows. The second K succeeds and the second H fails. That makes three correct answers out of four while the observer is still guessing. Four successes would require using recordings 2 and 3 on different letters, telling the observer exactly which letter to guess on those rows.

<!-- PROOF_END -->

With $m$ equally likely prompts for each of two answers, let $C$ count rows with a tick. Join opposite answers when they share a ticked column. Let $M$ be the maximum number of disjoint pairs joined this way. Here $C=4$ and $M=1$.

Take a fixed finite menu of recordings, each available on every row and reusable. Allow an oracle to choose a recording for each row, possibly at random. The observer knows the rule and the two possible answers and sees only the chosen recording. If the observer's best guessing accuracy may be at most $g$, the largest fraction of successful rows is

$$S^*(g)=\min\{C/(2m),\,g+M/(2m)\},\qquad 1/2\le g\le 1.$$

At chance in our table this gives $1/2+1/4=3/4$. Each matched pair lets us keep one extra success without giving away which answer was requested.

<!-- PROOF_START: Why a maximum matching gives both bounds -->

By König's theorem for bipartite graphs, a set of $M$ rows meets every edge. To see why, start from the unmatched rows on the left. Follow unmatched edges to the right and matched edges back to the left. No unmatched row on the right is reachable, since reversing the matched and unmatched edges on such a path would enlarge the matching. Take the unreached left rows and the reached right rows. They meet every edge and include exactly one endpoint of each matched edge.

Remove those rows. Each column now has successful rows of at most one answer, so the observer can guess that answer. Success outside the removed set costs at most $g$ in total probability. The removed rows add at most $M/(2m)$. Only $C$ rows can ever succeed.

Conversely give each matched pair a shared successful recording. Among the remaining rows, pair as many solvable rows as possible with opposite unsolvable rows, then pair the leftovers across answers. Each pair shares a recording that solves at least one member whenever possible. A pair of remaining solvable rows has no common tick, so it loses one success. If the remaining solvable counts are $a,b$ on sides of size $m-M$, there are $\max(0,a+b-(m-M))=\max(0,C-m-M)$ such losses. Every recording is equally likely for each answer. Switching a failed row to a successful recording raises success by $1/(2m)$ and raises optimal guessing by at most that much. Randomize the last switch for a fractional budget.

<!-- PROOF_END -->

For the first 512 Qwen prompts, take the eight recordings in each group as its menu. When we replaced the whole residual stream entering layer 29, all 512 prompts were solvable. We required chance guessing separately in each of 64 groups of eight. Their matchings contained 164 pairs altogether, allowing **256 + 164 = 420** successes. Using recordings of the 66 recomputed coordinates under suppression allowed only 208 successes even with unrestricted guessing. All 208 survived the chance constraint. The low ceiling in that case already applied before we restricted the observer to chance.

[The complete account](https://localsymmetry.github.io/hidden-information-book/feature-roles.html) gives the graded version, the failed predictions, the scope of the Lean checks and the results on unfamiliar letters.

#### What would count as evidence of loss?

Return to the handwritten 7. A reader trained only to say *odd* can make a 1 and a 7 sound identical. In the frozen network we could recover the old digit accuracy by fitting a new reader. With full fine-tuning we could recover only part of it that way.

Suppose one student says, “The missing digits are gone.” Another says, “A different reader might find them.” What observation would settle the argument for a particular pair of images?

<!-- PROOF_START: Compare the states at a complete cut -->
Hold the outside context fixed. If the two images produce exactly the same state at a complete cut, every deterministic reader downstream gives the same answer. If the states differ, some reader on that pair can distinguish them. For example, project both onto the line through the two states and threshold halfway between them. This argument says nothing about unseen handwriting. To test a reader on new writers, fit it without their data and evaluate on their examples.
<!-- PROOF_END -->

The decoder experiments add another question. If a particular set of coordinates differs, can we write new values there and keep the answers to other questions fixed? In the two-box task, an edit that seemed to work destroyed the second letter as soon as the donor disagreed. Chapter 15 asks when a network can support independent changes and how much space they require.

#### Sources and contributions for Chapter 14

**What we contribute.** Theorem 14.1 combines rival selection, separate arithmetic and geometric pools, global normalization and a correction for fixed group masses. Theorem 14.2 gives a two-pass reconstruction for a single cycle and the sharp error for each specified contrast, followed by a binary reward calculation. The project uses four checks for predictive evidence. The swapped-rate example and the digit and ink experiments include both confirmed and failed predictions. Theorem 14.3 gives a sharp bound for a finite message. Our decoder experiment tests whether the predicted message actually transfers between prompts. The two-box experiment tests every subset of seven positions under two donor rules. Its exact choice description is confined to those grids. Theorem 14.4 derives a shared codebook from overlapping pairs at a tight alphabet size. The switchboard, partner transfer bound and twin circuits are exact constructions. Our [Qwen comparison](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/community) adapts the neuron community tests of Shilov and colleagues. We contribute the controlled transfer task, two ways to reselect members, and a comparison on the same eligible tests. Neither refinement established a reliable advantage. Priority for the quantitative statements is open.

The matching argument draws on [optimal transport and robust classification](https://proceedings.neurips.cc/paper/2019/file/02bf86214e264535e3412283e817deaa-Paper.pdf) and [privacy-preserving signals](https://kaihaoyang.com/wp-content/uploads/2024/09/Privacy-Preserving-Signals.pdf). The intervention questions build on [Shilov et al.](https://static.goodfire.ai/neuron-communities/neuron-communities-paper.pdf), [Gong et al.](https://arxiv.org/abs/2607.01940) and [the previous Qwen comparison](https://github.com/LocalSymmetry/hidden-information-book/tree/12b8fae242b26f95a9d2e5a00f23e0434de5a0c2/labs/community).

[Recorded examples and scoring rules](https://localsymmetry.github.io/hidden-information-book/records.html#qwen-and-the-four-row-problem). The proof for two answers assumes equal class sizes and allows randomized choices within a fixed menu of recordings.

##### Earlier and related work

- [Elazar et al. (2021), Amnesic Probing](https://aclanthology.org/2021.tacl-1.10/). They remove linearly decodable information from a representation and measure the effect on prediction. Our transfer experiment asks what happens when we replace a recording with one from another prompt.
- [Sharma, Dawes and Raval (2026), Dissociating Decodability and Causal Use in Bracket-Sequence Transformers](https://arxiv.org/abs/2604.22128). Their models encode several facts about a stack of brackets. Masking attention to the top of the stack hurt long-distance accuracy more than removing the tested low-dimensional signals from the residual stream.
- [Eckart & Young (1936), The Approximation of One Matrix by Another of Lower Rank](https://doi.org/10.1007/BF02288367). Best low-rank approximation in Frobenius norm. The Gaussian quadratic variance identity turns the discarded squared singular values into Problem 4.4’s prediction error.
- [Clopper & Pearson (1934), The Use of Confidence or Fiducial Limits Illustrated in the Case of the Binomial](https://doi.org/10.1093/biomet/26.4.404). Gate II uses a one-sided exact binomial limit with a separate Bonferroni adjustment. Shared-entity comparisons need their own dependence analysis.
- [Chernozhukov et al. (2018), Double/debiased machine learning for treatment and structural parameters](https://doi.org/10.1111/ectj.12097). Orthogonal scores and cross-fitting explain the product of nuisance errors under suitable conditions. A single residual alone can have first-order bias.
- [Rafailov et al. (2023), Direct Preference Optimization: Your Language Model Is Secretly a Reward Model](https://arxiv.org/abs/2305.18290). Equations 4–5 connect the reference-weighted exponential tilt and the implied reward. The chapter compares unrestricted optima and makes no empirical claim about an RLHF run.
- [Du, Hu & Lee (2018), Algorithmic Regularization in Learning Deep Homogeneous Models: Layers are Automatically Balanced](https://papers.nips.cc/paper_files/paper/2018/hash/fe131d7f5a6b38b23cc967316c13dae2-Abstract.html). The scalar balance invariant follows after rescaling the factors by their learning rates. The finite-step swap argument uses a separate symmetry.
- [Jeffrey (1988), Conditioning, kinematics, and exchangeability](https://www.cambridge.org/core/books/abs/probability-and-the-art-of-judgment/conditioning-kinematics-and-exchangeability-1988/E06836F98796C52E0F49B0CB20868840). Probability kinematics revises partition masses while retaining within-group conditionals. The frozen reader implements this update.
- [Barlow & Brunk (1972), The Isotonic Regression Problem and Its Dual](https://doi.org/10.1080/01621459.1972.10481216). Order-constrained fitting and dual optimality are antecedents of Theorem 14.1. The chapter selects the rivals and solves two KL objectives on a probability simplex.
- [Li et al. (2019), Certified Adversarial Robustness with Additive Noise](https://proceedings.neurips.cc/paper_files/paper/2019/file/335cd1b90bfa4ee70b39d08a4ae0cf2d-Paper.pdf). Lemma 1 gives a Rényi bound for changing the winner. In the order-one limit it recovers the reverse KL cost for a single group and one challenger.
- [Jochmans & Weidner (2019), Fixed-Effect Regressions on Network Data](https://arxiv.org/abs/1608.01532). Connectedness identifies additive effects up to normalization. Once the presentation offset is removed, two orderings form a bipartite design with one connected component per permutation cycle.
- [Chujie Zheng et al. (2024), Large Language Models Are Not Robust Multiple Choice Selectors](https://arxiv.org/abs/2309.03882). PriDe separates option content and identifier priors in log probabilities. Its estimation scheme includes the full set of cyclic shifts.
- [Zeng et al. (2026), LLM-RankFusion: Mitigating Intrinsic Inconsistency in LLM-based Ranking](https://openreview.net/notes/edits/attachment?id=VJ78wIm5pm&name=pdf). Section 4.1.2, pp. 6–7 averages log-odds from swapped presentations to cancel additive position bias. This is exactly the two-choice case of Theorem 14.2.
- [Jinquan Zheng et al. (2026), Mitigating Selection Bias in Large Language Models via Permutation-Aware GRPO](https://aclanthology.org/2026.acl-long.1621/). Section 3 combines accuracy and consistency across permutations. The binary derivative here uses a different reward, paying for two independent correct choices.
- [M. C. Chakrabarti (1963), On the C-matrix in design of experiments, via Peter J. Cameron, Block designs](https://webspace.maths.qmul.ac.uk/p.j.cameron/design/encyc/topics/bd.pdf#page=4). Cameron’s Theorem 1 attributes the connected-design criterion to Chakrabarti. Treat contents as treatments and positions as blocks after removing presentation offsets. The cycle identifies every contrast.
- [Shubham Anand Jain et al. (2022), PAC Mode Estimation using PPR Martingale Confidence Sequences](https://proceedings.mlr.press/v151/anand-jain22a/anand-jain22a.pdf#page=25). Appendix D gives the forward KL boundary in the one-group, one-rival case. Theorem 14.1 also considers multiple prescribed ranks, reverse KL and fixed group masses.
- [Kaynak & Alpaydin (1998), Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits). The book’s handwriting studies re-split the 1,797 examples distributed with scikit-learn. These experiments use a different sample from the MNIST study in Chapter 3.
- [scikit-learn contributors, load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). Documents the 8 × 8 images and their source in the UCI test subset.
- [Geiger et al., Causal Abstraction](https://arxiv.org/abs/2301.04709) develop the interchange framework. [Makelov, Lange and Nanda](https://arxiv.org/abs/2311.17030) explain how an apparent effect can mislead in subspace patching. Our native intervention replaces the full vector at one site.
- [Feng and Steinhardt](https://arxiv.org/abs/2310.17191) study contextual binding. [Yang et al.](https://arxiv.org/abs/2402.16837) and [Biran et al.](https://arxiv.org/abs/2406.12775) investigate intermediate entities in multi-hop queries. The controlled permutations here distinguish the possible answers without relying on factual recall.
- [Vinyals, Fortunato and Jaitly, Pointer Networks](https://arxiv.org/abs/1506.03134) use attention to point into an input. [See, Liu and Manning](https://arxiv.org/abs/1704.04368) sum copy probabilities over occurrences. [Cohen, TensorLog](https://arxiv.org/abs/1605.06523) and [Yang, Yang and Cohen, Neural LP](https://arxiv.org/abs/1702.08367) connect rule execution to differentiable operations on relations.
- [Witsenhausen (1976)](https://doi.org/10.1109/TIT.1976.1055607) treats zero-error coding with side information. [Ding and Rhee (2013)](https://doi.org/10.4169/college.math.j.44.2.108) give the exact stochastic inverse result. A [discussion of near inverses](https://math.stackexchange.com/questions/5119790/inverse-of-a-stochastic-matrix-is-nearly-stochastic-iff-it-is-nearly-permutation) uses a different error criterion. Theorem 14.3 uses minimum diagonal success and a sharp row bound. Priority for this quantitative formulation is open.
- [Qwen Team, Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) describes the model family. The restricted letter-choice results are Gnomon experiments.
- [Bojie Li, Models Take Notes at Prefill](https://arxiv.org/abs/2606.17107) reports that the cache can retain a conclusion after the field changes. [Loos and Eberle](https://arxiv.org/abs/2610.41480) examine KV-cache patching. [Zhang and Nanda](https://arxiv.org/abs/2309.16042) analyze how patch design and scoring affect conclusions.
- [Shilov et al., Large-scale Neuron Community Discovery](https://static.goodfire.ai/neuron-communities/neuron-communities-paper.pdf#page=24) give the copying group and its subset ablations. [Ma et al., Hidden APIs in Language Models](https://arxiv.org/abs/2607.27617) compare hidden states by their later use and evaluate transfers. [Huang et al., RAVEL](https://aclanthology.org/2024.acl-long.470/) test changes alongside protected attributes.
- [Makelov, Lange and Nanda](https://arxiv.org/abs/2311.17030) explain how an edit can activate an otherwise dormant path. [Liu and Chen](https://arxiv.org/abs/2609.39243) test deliberately planted routes. Our two small circuits give an exact indistinguishability example at a specified cut.
- [Keysers et al.](https://arxiv.org/abs/1912.09713) separate familiar components from novel combinations. [Yao et al.](https://arxiv.org/abs/2311.04056) study identification from overlapping views under different assumptions. The four questions use elementary permutation conjugation. Choosing questions by pair separation uses classical test cover and minimum distance.
- [De Bontridder et al.](https://iris.landsbokasafn.is/en/publications/approximation-algorithms-for-the-test-cover-problem/) treat test cover. [Hamming (1950)](https://zoo.cs.yale.edu/classes/cs323/doc/Hamming.pdf) develops error-correcting codes. We use the same separation principle for questions with several possible answers.

##### Project records

- [Can the same neurons explain and move an answer?](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/community) gives the plans, code and intervention records. We adapted the [Goodfire implementation](https://github.com/goodfire-ai/neuron-communities/tree/f0fc9db972992ac00598812f998c5ce26ff9f4db) to [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) and [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext). The comparison uses the [Curveball null model](https://www.nature.com/articles/ncomms5114) and a local implementation of [Leiden clustering](https://arxiv.org/abs/1810.08473).

- [Gnomon, What does the signal carry?](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Probes.md) gives the probe designs. [Proofs and limits](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Switchboard.md) sharpens the error threshold when the reader covers every transcript. [Executable checks](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/check_probes.py) reproduce the finite cases.
- [Gnomon, A fact and its consequences](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/boundary). The two seven-position grids include the failed projection from matched to conflicting donors.
- [Gnomon, Decoder messages](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/decoder_bridge). The study includes the message proof checks, query training, full-forward controls and direction tests.
- [LocalSymmetry / Gnomon (2026), Rank calculations](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/labs/rank_cost.py). Numerical tests of the two KL directions, with the hypotheses in the chapter.
- [LocalSymmetry / Gnomon (2026), Cyclic score recovery](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/labs/cyclic_readout.py). Checks the error bound, sharpness witnesses and the binary reward derivative.
- [LocalSymmetry / Gnomon (2026), Digit study by seed](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/labs/digits_results.json). The same test split is reused across seeds. This file records the project’s runs.
- [LocalSymmetry / Gnomon (2026), NEURAL-DISTILL-04](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_neural_lab.json#L2314-L2350). The dense experiment reports shifted centered R² of 0.99741 and 0.04783. The full and rank-two fits illustrate the population bound. The [gate outcomes and confidence limits](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_neural_lab.json#L2349-L2494) distinguish concordance from utility.
- [LocalSymmetry / Gnomon (2026), REL-PARENT-06](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_signal_lab.json#L919-L926). The [lookup code](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/signal_data_lab.py#L1646-L1657) uses a random sign shared by all rows of one parent.
- [LocalSymmetry / Gnomon (2026), Neural Signal Discovery Theory](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/neural-signal-discovery-and-info-theory/treatises/NEURAL_SIGNAL_DISCOVERY_THEORY.md#L239-L258). Sections 6 and 8 describe the test budget and the laboratory outcomes. The [summary](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/neural-signal-discovery-and-info-theory/treatises/NEURAL_SIGNAL_DISCOVERY_THEORY.md#L26) reports the 51 exact checks and 46 predictions. The result files alone cannot establish the timing of the protocol.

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

**(b)** A fraud study has 250,000 transactions from 10,000 customers across four regional banks. It will test five frozen candidates, including a dense neural network and several simpler models. Design the discovery, confirmation and shifted splits. Assume a single valid one-sided concordance test per candidate for Gate II. Give the Bonferroni threshold for a familywise error rate of $0.05$. If all comparisons succeed, how many independent comparisons from the same population would suffice for the adjusted one-sided binomial check? Why include the dense model?

<!-- SOLUTION_START: Worked solution to Problem 4.4 -->
**(a)** Write $A=I_d/\sqrt{2d}$. For symmetric $M$, the Gaussian identity in Chapter 13 gives $\operatorname{Var}(Z^\top MZ)=2\|M\|_F^2$. Hence $\operatorname{Var}(Y)=1$. Every singular value of $A$ is $1/\sqrt{2d}$. For a rank bound $r\le d$, Eckart–Young gives

$$\mathbb E[(Y-\widehat Y)^2]=2\|A-B\|_F^2\ge2\sum_{j>r}\sigma_j(A)^2=1-\frac rd.$$

Choose any rank-$r$ orthogonal projector $P$ and take $B=P/\sqrt{2d}$. The error attains the lower bound. At $d=30$, $r=3$ the smallest mean squared error is $0.90$ and the largest $R^2$ is $0.10$.

**(b)** Reserve Bank 4 before fitting anything. Exclude its customers from the other splits, resolving customer identities across banks. Among the remaining customers at Banks 1 through 3, assign about $60\%$ to discovery and $40\%$ to confirmation by a fixed random split of customer IDs. Keep every transaction for a given customer on the same side. Fit and choose candidates entirely within discovery. Check direction and agreement across the three confirmation environments, then evaluate shifted utility at Bank 4.

Use $0.05/5=0.01$ per candidate. With independent, identically distributed Bernoulli comparisons, require a one-sided 99% Clopper–Pearson lower bound above $0.5$. Do not reuse customers across pairs in that binomial calculation. If tests or sampling units differ, revise the multiplicity and dependence analysis accordingly.

With $n$ wins in $n$ trials the one-sided lower limit $p_L$ solves $p_L^n=0.01$. For six wins it is about $0.464$. For seven it is about $0.518$, so seven successes in seven trials would suffice for that check at a fixed sample size. Repeatedly testing until the limit clears $0.5$ would require a different procedure.

The dense candidate gets one of the five tests. Part (a) shows why an unsuccessful short approximation could hide a useful predictor. The full model still has to pass the same checks as the others.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->
