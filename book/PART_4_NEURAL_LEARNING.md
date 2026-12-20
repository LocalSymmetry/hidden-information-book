# PART IV — HOW NEURAL NETWORKS LEARN HIDDEN INFORMATION

Part III asked what a fixed bank of neurons can *see*. Now we turn the optimizer on. Why does gradient descent learn some visible signals $1{,}000\times$ faster than others? Why does an overparameterized neural network starve weak signals even from isotropic initialization? Why do fast shortcuts hijack training? And once a model *does* converge, how do you prove statistically — without fooling yourself via data leakage, wrong denominators, or floating-point floors — that it discovered something real?

---

## Chapter 12 — What Neural Networks Learn First
### *Spectral Learning Speed, the SwiGLU Binding Leap, and Fidelity Debt*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[EMPIRICAL]`

[Sources and contributions](#sources-and-contributions-for-chapter-12)

> **TL;DR — Diagnostic Card**
> - **Symptom:** Two patterns are both 100% visible to your architecture, yet gradient descent masters one in 10 steps while the other stalls indefinitely.
> - **Hidden Cause:** Fixed-feature residuals decay on time scales $1/\lambda_j$ for positive eigenvalues. In our one-gate model a positive parent alignment changes the loss near $z=0$ from third order or flatter to negative quadratic curvature.
> - **Core Law (SwiGLU Binding Leap):** With $\alpha=u^\top w_*>0$, the loss has curvature $-6c_2\alpha$ along the target geodesic at $z=0$. In a chain that transmits only a scalar fraction $\alpha_j$ per step, the retained fraction is $\prod_{j=1}^{k-1}\alpha_j$.
> - **5-Minute Check:** Check whether target interactions have observable lower-order parents; use multiplicative gating (SwiGLU/GEGLU) when a hierarchical staircase exists, and verify parent fidelity before stacking depth.

#### Opening Failure & Intuition

Train a wide fixed-feature neural network by gradient descent on squared loss $\mathcal{L} = \frac{1}{2}\mathbb{E}[(f(X) - g(X))^2]$. Suppose the true target $g$ contains two completely observable components: Component 1 has normalized probe eigenvalue $\lambda_1 = 10$, and Component 2 has eigenvalue $\lambda_2 = 0.01$. Both modes have positive eigenvalues. With step size $\eta=0.001$, the residual multiplier after 1,000 steps is $(1-\eta\lambda_j)^{1000}$. The fast mode retains about 0.0043% of its initial residual and the slow mode retains 99.005%.

Now switch to a *trainable* SwiGLU layer trying to learn the 3-way cubic interaction $g(X) = H_3(w_*^\top X) = (w_*^\top X)^3 - 3(w_*^\top X)$ in $d = 64$ dimensions:
- Starting from random weights with zero parent alignment ($\alpha = 0$): **0 out of 128 runs** escape the origin.
- Giving the gate's multiplier $u$ an imperfect, noisy "parent" alignment $\alpha = u^\top w_* = 0.7$: **128 out of 128 runs** snap cleanly onto $w_*$ in median time **`3.16`**!

#### Exact Mathematics Built From Basics

##### 1. Fixed-Feature Spectral Learning Speed (`ACT.3b`)
In the continuous-time small-step limit (**gradient flow**) on a fixed feature space with normalized Gram operator $C_\phi$, the prediction residual $e_t := f_t - g$ obeys the linear differential equation:
$$\dot e_t = -C_\phi\, e_t \quad \Longrightarrow \quad e_t = e^{-t C_\phi}\, e_0.$$
In the eigenvector basis $C_\phi e_j = \lambda_j e_j$, each mode decays independently as $\langle e_t, e_j\rangle = e^{-\lambda_j t}\langle e_0, e_j\rangle$. Reducing error on mode $j$ to fraction $\epsilon$ takes time
$$t_\epsilon = \frac{\log(1/\epsilon)}{\lambda_j}.$$
So $\lambda_1 = 10$ vs. $\lambda_2 = 0.01$ is a literal **$1{,}000\times$ training-time gap**. When internal weights also train (true feature learning), the operator evolves as $\dot e_t = -J_t J_t^* e_t$, letting networks escape fixed-kernel limits — and also creating nonlinear saddles.

##### 2. The SwiGLU Partial-Parent Binding Leap
For $X \sim \mathcal{N}(0, I_d)$, target $g(X) = H_3(w_*^\top X)$, and a unit-norm SwiGLU neuron $B_{u,v}(X) = (u^\top X)\operatorname{SiLU}(v^\top X)$ with parent alignment $\alpha = u^\top w_*$, gate alignment $z = v^\top w_*$, and cross-overlap $h = u^\top v$, exact Gaussian integration yields:
$$\mathcal{C}(u, v) = \mathbb{E}\bigl[g(X)\,B_{u,v}(X)\bigr] = 3 c_2 \alpha z^2 + D_\sigma h z^3,$$
Take $u,v,w_*$ to be unit vectors, $G\sim\mathcal N(0,1)$ and $\sigma=\operatorname{SiLU}$. Three Gaussian integrations by parts along $w_*$ differentiate the linear factor either once or zero times. In the second case, integrating the remaining $u^\top X$ factor by parts gives the term containing $h$. Thus $c_2=\mathbb E[\sigma''(G)]\approx0.350845$ and $D_\sigma=\mathbb E[\sigma^{(4)}(G)]\approx-0.185206$.

Evaluate the negative-correlation loss $\mathcal{J}(v) = -\mathcal{C}(u, v)$ moving away from an orthogonal start ($z = 0$) along $v(t) = v_0 \cos t + w_* \sin t$:
- **Without a parent ($\alpha=0$).** Write $h_0=u^\top v_0$. Then $\mathcal J(v(t))=-D_\sigma h_0 t^3+O(t^4)$. The cubic term requires $h_0\ne0$. Along this one-dimensional path, growth from a small seed on the side $D_\sigma h_0 z_0>0$ takes time $\Theta(1/|z_0|)$ to reach a fixed small threshold. The opposite side approaches zero.
- **With ANY imperfect parent ($\alpha > 0$):** the second derivative immediately turns strictly negative:
  $$\left.\frac{d^2}{dt^2}\mathcal{J}(v(t))\right|_{t=0} = -6 c_2 \alpha < 0.$$
  With $u$ fixed, an exactly orthogonal gate remains stationary in noiseless gradient flow. For fixed $\alpha>0$ and $0<z_0<z_1$ in a sufficiently small neighborhood, the leading escape law is $T=\log(z_1/z_0)/(6c_2\alpha)+O(1)$ as $z_0\downarrow0$. At $\alpha=0.7$ the curvature is $-1.473551$. The linearized flow predicts $3.125$ time units from $10^{-3}$ to $0.1$ and our reported $d = 64$ experiment (`PARITY-DYN-02`) measured curvature **`-1.473551`** (error `7.5e-9`) and **`128/128`** escapes at median time **`3.16`** vs. **`0/128`** at $\alpha = 0$.

#### When This Works — and Where It Breaks
- **Strengths.** A fixed, positively aligned multiplier gives a direct route to faster local escape for this Gaussian cubic target.
- **Limitations (Fidelity Debt).** Suppose each transition transmits just $\alpha_j$ times the preceding signal. Then $\alpha_{\mathrm{eff}}=\prod_{j=1}^{k-1}\alpha_j$. For a sample mean at fixed per-sample variance, matching the original signal-to-noise ratio takes $\alpha_{\mathrm{eff}}^{-2}$ times as many samples. Nine transitions at $0.5$ cost a factor of $4^9=262{,}144$. Separately, statistical-query lower bounds apply to large parity families at specified tolerances. There are only $\binom{d}{k}$ possible supports of size $k$, polynomial in $d$ for fixed $k$.

#### Practitioner Checklist & Next Bridge
- **Separate *representability* (Part III) from *learning speed* (Part IV).** An activation can represent a function and still take infeasible steps to learn it.
- **Verify whether intermediate parent signals exist before adding multiplicative depth.**
- *Next.* Two learnable signals can arrive at different times. We will separate this delay from a shortcut that suppresses learning of another feature.

#### Sources and contributions for Chapter 12

**What we contribute.** The chapter computes the Gaussian H₃ correlation of one SwiGLU unit, including the cross-overlap term. It uses the resulting curvature to predict a local escape time and compares it with the reported PARITY-DYN-02 runs.

##### Earlier and related work

- [Jacot, Gabriel & Hongler (2018), Neural Tangent Kernel: Convergence and Generalization in Neural Networks](https://arxiv.org/abs/1806.07572). Section 5 gives least-squares kernel flow and spectral decay. ACT.3b uses its fixed-feature case. A moving tangent kernel requires the time-dependent equation.
- [Shazeer (2020), GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202). Defines the SwiGLU and GEGLU feed-forward variants. The Gaussian cubic target and curvature calculation are separate.
- [Janzamin, Sedghi & Anandkumar (2014), Score Function Features for Discriminative Learning: Matrix and Tensor Framework](https://arxiv.org/abs/1412.2863). Theorem 6 gives higher-order integration by parts. For a standard Gaussian the third score in a unit direction is the probabilists’ Hermite polynomial H₃.
- [Ben Arous, Gheissari & Jagannath (2021), Online stochastic gradient descent on non-convex losses from high-dimensional inference](https://jmlr.org/papers/v22/20-1288.html). The information exponent relates the first nonzero local term to learning times in online high-dimensional inference. The chapter instead times a specified population flow with one parent held fixed.
- [Abbe, Boix Adserà & Misiakiewicz (2023), SGD learning on neural networks: leap complexity and saddle-to-saddle dynamics](https://proceedings.mlr.press/v195/abbe23a.html). Prior work on leap complexity, successive feature acquisition and saddle escape. Its learning guarantees depend on the target class and algorithm.
- [Kearns (1998), Efficient Noise-Tolerant Learning from Statistical Queries](https://homepages.math.uic.edu/~lreyzin/papers/kearns98.pdf). Theorem 5 concerns learning the class of all Boolean parities through statistical queries. It does not give exponential hardness in dimension for a fixed parity degree.

##### Project records

- [LocalSymmetry / Gnomon (2026), PARITY-DYN-02 outcomes](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_neural_lab.json#L483-L510). The recorded finite difference is −1.47355086. Hit fractions are 1 and 0 for a partial anchor and a frozen orthogonal parent. The median time for the first condition is 3.16.
- [LocalSymmetry / Gnomon (2026), Neural discovery lab](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/neural_discovery_lab.py#L349-L418). The code sets dimension 64 and 128 repetitions and records the first crossing of 0.1. The result file records a protocol hash. This review did not establish when the protocol was frozen.

---

## Chapter 13 — When Learning One Pattern Prevents Learning Another
### *Riccati Dynamics and Unequal Learning Times, Coverage vs. Weight Decay, Environment Agreement, and the `ShiftDepth` Shortcut Catch*

> **Badges:** `[PROVED]` · `[EMPIRICAL]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-13)

> **TL;DR — Diagnostic Card**
> - **Symptom:** A wide neural network fits the training set cleanly — even achieving 100% validation accuracy — yet collapses to 0% under a slight change in task depth or deployment environment.
> - **Hidden Cause:** Even independent quadratic modes can reach their targets at very different times. Weight decay can drive a weak mode to zero, and a shortcut shared by the training and validation splits can hide a failure under a change in depth.
> - **Core Law.** At the strong mode’s halfway time, the weaker mode scales as $\Theta(c_0^{1-\alpha_2/\alpha_1})$ for fixed teacher eigenvalues. In the standardized two-feature model, the coefficient on the squared invariant residual becomes $C_{\mathrm{env}}=1-\bar\rho^2+\lambda\operatorname{Var}_\omega(\rho_e)$.
> - **5-Minute Check:** Always include an equal-parameter baseline AND a depth/environment-shifted control (`ShiftDepth`) before celebrating 100% benchmark accuracy.

#### Opening Failure & Intuition

Suppose you train a 256-neuron network from perfectly isotropic random weights on a task with two genuine signals: strong $\alpha_1 = 1.0$ and weaker $\alpha_2 = 0.2$. Surely 256 neurons keep ample capacity on $\alpha_2$? By the time the stronger mode is half-learned, the weaker one can still be tiny. It grows throughout the run. Its value at this checkpoint tends to zero as the initialization scale tends to zero.

Even more vividly, consider a real bug we caught in our own Stage 2 looped-Transformer benchmark (`Qwen/Qwen3-4B` register-tracking pilot, 2026):
- In **v1** of our synthetic multi-hop register-tracking generator, both a looped model (`G3`) and an equal-parameter nonrecurrent control (`B3`) shot straight to **`100.0%` accuracy** on in-distribution validation (`confirm_id`) AND **`100.0%` accuracy** on a reformatted prompt (`shifted_format`)!
- Yet on the reported **`shifted_depth`** split (changing hop count from $5 \to 7$), **BOTH models collapsed to `0.0%`!!**
- Why? One subtle line in the data generator (`chain_vars = [vars_used[i % n_vars] ...]`) caused the target variable to inherit the *first printed digit* whenever `hops < n_vars`, and always overwrite it when `hops == n_vars`. Both models’ scores are consistent with that shortcut. To identify the rule they used, vary the first digit while holding the correct final value fixed. Without our equal-parameter `B3` control and `ShiftDepth` anti-shortcut gate, a naive evaluation would have reported a spurious `100%` breakthrough.

#### Exact Mathematics Built From Basics

##### 1. The Riccati Equation and Unequal Learning Times
For $X\sim\mathcal N(0,I_d)$ and symmetric $D$ with $\alpha_1>\alpha_2>\cdots>0$, define $Y_D=(X^\top D X-\operatorname{tr}D)/\sqrt2$. Use the same formula for the student $C=W^\top W$. The Gaussian second moment gives $\mathcal L=\tfrac14\mathbb E[(Y_C-Y_D)^2]=\tfrac14\|C-D\|_F^2$, so $\dot W=W(D-C)$. Differentiating $C$ gives the matrix equation below. For $C(0)=c_0 I$ with $0<c_0<\min(\alpha_1/2,\alpha_2)$, the matrices commute and each mode follows its own logistic curve.
$$\dot C = D C + C D - 2 C^2 \quad \Longleftrightarrow \quad \dot c_j = 2\alpha_j c_j - 2 c_j^2, \qquad c_j(t) = \frac{\alpha_j c_0}{c_0 + (\alpha_j - c_0)e^{-2\alpha_j t}}.$$
At time $T_1 = \frac{1}{2\alpha_1}\log((\alpha_1 - c_0)/c_0)$ when dominant mode $\alpha_1$ reaches half-saturation ($c_1(T_1) = \alpha_1/2$), weaker mode $\alpha_2$ sits at:
$$c_2(T_1)\sim \alpha_1^{\alpha_2/\alpha_1} c_0^{\,1-\alpha_2/\alpha_1}\xrightarrow{c_0\downarrow0}0.$$
Now compare two regularizers:
- **Ordinary weight decay** $\frac{\lambda}{2}\|W\|_F^2$ shifts every growth rate to $\alpha_j - \lambda$ — **permanently killing** every genuine mode with $\alpha_j \le \lambda$.
- **Coverage regularization** $\frac{\gamma}{4}\|C - \tau I\|_F^2$ produces steady state $C_\infty = \frac{D + \gamma\tau I}{1 + \gamma}$, guaranteeing a strict measurement floor $\lambda_{\min}(C_\infty) \ge \frac{\gamma\tau}{1 + \gamma} > 0$ in every direction!

##### 2. Shortcut Starvation & Unit-Normalized Environment Agreement
Let $S,G$ have mean zero and unit variance in each environment, with $\rho_e=\mathbb E_e[SG]$, and let $\bar\rho=\sum_e\omega_e\rho_e$ for nonnegative weights summing to one. For residual $r=aS-bG$, the shortcut optimum is $a=b\bar\rho$. The pooled mean square is then $b^2(1-\bar\rho^2)$. The normalized population moment $g_e=\mathbb E_e[Sr]/\mathbb E_e[S^2]=a-b\rho_e$ has variance $b^2\operatorname{Var}_\omega(\rho_e)$. Hence the minimized objective below is $b^2 C_{\mathrm{env}}/2$. The sample normalization needs a positive second moment in each environment. The same correlation formula holds exactly for samples standardized within each environment.

When training spans multiple environments with *same-sign* varying correlations — e.g., $\rho_1 = +0.995$ and $\rho_2 = +0.85$ (so environment reweighting cannot cancel them!) — normalize the shortcut per environment via $P_i := S_i / \widehat{\mathbb{E}}_{e(i)}[S^2]$ so $\frac{1}{n_e}\sum_{i \in e} P_i S_i = 1$ identically in every environment, and penalize inter-environment variance of $g_e := \frac{1}{n_e}\sum_{i \in e} P_i r_{\theta, i}$:
$$\mathcal{J}(\theta) = \frac{1}{2}\sum_e \omega_e \mathbb{E}_e[r_\theta^2] + \frac{\lambda}{2}\operatorname{Var}_\omega(g_e) \quad \Longrightarrow \quad C_{\mathrm{env}} = 1 - \bar\rho^2 + \lambda\operatorname{Var}_\omega(\rho_e).$$
In our reported benchmark `SHORTCUT-CAP-03B` ($\rho = +0.995, +0.85$), both pooled ERM and balanced ERM stalled at shifted MSE **`3.7704`**, while unit-normalized environment agreement slashed shifted MSE **`28,498×`** to **`0.000132`** (`cos = 0.99999`).

#### When This Works — and Where It Breaks
- **Strengths.** With unequal correlations of the same sign, the penalty increases the coefficient of the remaining invariant error even when no mixture cancels the shortcut.
- **Limits.** Equal correlations across training environments give this penalty zero lift. Different causal models can agree on the observed training distribution, in which case distinguishing them requires additional information. A large penalty also changes the stable step-size range.

#### Practitioner Checklist & Next Bridge
- **Never trust an in-distribution 100% score without a symmetry/depth-shifted control (`ShiftDepth`) and an equal-parameter baseline.**
- **Compare coverage and weight decay on held-out weak signals.** A positive Gram floor preserves directions, including ones that may carry only noise.
- *Next:* Chapter 14 shows how to check a discovery for selection bias, numerical error and lost signal.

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

- [LocalSymmetry / Gnomon (2026), SHORTCUT-CAP-03](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_neural_lab.json#L693-L825). Case 3B records the two ordinary arms at 3.770439 and the normalized arm at 0.000132305 shifted MSE. The large ratio is specific to this synthetic setup. The register study requires a separate run record.

---

## Chapter 14 — How to Know Whether a Hidden Signal Is Real
### *Empirical Whitening, Dense-Signal Floors, the Four-Certificate Gate, Denominator Traps, and BF16 Precision Audits*

> **Badges:** `[PROVED]` · `[EMPIRICAL]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-14)

[The handwritten 7](#opening-failure-intuition) · [Checking the evidence](#checking-the-evidence) · [Changing the scores](#change-one-answer-and-keep-the-others) · [Following a letter](#can-we-read-a-decoder-s-intermediate-answer) · [The 66 neurons](#can-the-same-neurons-explain-and-move-an-answer) · [The drawer experiment](#where-was-the-letter)

> **TL;DR — Diagnostic Card**
> - **Symptom:** A freshly discovered feature or causal-intervention metric shows an exciting effect ($p < 10^{-6}$ or a large interaction term), yet fails to replicate in deployment or vanishes under higher precision.
> - **Hidden Cause:** Four silent traps ruin real ML studies: (1) post-selection / row-splitting leakage, (2) forced low-rank distillation destroying dense signals, (3) miscounted effective sample denominators, and (4) low-precision floating-point (`BF16`) ULP floors faking causal interactions.
> - **Core Law (Four-Certificate Gate):** Do ALL adaptive search, whitening, and distillation strictly inside an entity-split Discovery partition; freeze candidates (keeping undistilled dense models eligible!); certify strictly on independent Confirmation + Shifted Deployment splits with precision-floor controls.
> - **5-Minute Check:** Split at the entity level, log exact scored-position denominators, and rerun any small mechanistic perturbation in FP32 to verify it sits comfortably above 1 ULP.

#### Opening Failure & Intuition

A student writes a 7. Yesterday the network answered **seven**. Today it answers **odd**. If we ask whether the mark was a 1 or a 7, can the network still tell us?

#### The answer disappeared. Did the distinction?

There are three experiments here. Read the answer the model volunteers. Keep its hidden state and fit a different reader. Finally, change the input while holding everything else fixed and follow the distinction through every route to the answer. The first experiment measures behavior, the second measures access, and the third can locate a loss.

##### Two features and a switch

Let $u,v$ be independent fair signs. The original log-odds are $1.2u+v$. Training now rewards $1.2u$. An encoder that sends $(u,v)$ to a reader with weights $(1.2,0)$ gives the same answer as an encoder that sends $(u,0)$ to a reader with weights $(1.2,1)$. Only the first can answer our old question about $v$.

**Why can training look like pruning?** With a positive target distribution $q$, the excess population loss of supervised fine-tuning (SFT) is $D_{\mathrm{KL}}(q\Vert p)$. In an idealized model of reinforcement learning from human feedback (RLHF), a positive reference policy $p_0$, reward $r$ and penalty $\beta>0$ give

$$
J(p)=\sum_i p_i r_i-\beta D_{\mathrm{KL}}(p\Vert p_0),\qquad
q_i=\frac{p_{0i}e^{r_i/\beta}}{\sum_j p_{0j}e^{r_j/\beta}}.
$$

Substitute $\log q_i$ to obtain $J(q)-J(p)=\beta D_{\mathrm{KL}}(p\Vert q)$. Choosing $r_i=\beta\log(q_i/p_{0i})$ makes the unrestricted optima coincide. A relative penalty of $5\beta$ cuts one answer's odds against another by a factor of about 148. An answer can virtually vanish from ordinary samples. Nothing in the calculation requires deleting a weight, and a reward favoring a rare answer can increase diversity. The comparison holds for distributions over a specified outcome set. Real feedback pipelines add reward estimation, sampling, and optimization effects. See [Rafailov et al., equations 4 and 5](https://arxiv.org/abs/2305.18290).

##### A prediction you can test before training

Make the encoder emit $av$ and the reader multiply by $b$. The new log-odds are $1.2u+abv$. Start two copies at $a=b=1$. In one, train the encoder four times more slowly than the reader. In the other, exchange the rates. **At which update will the predictions first differ?**

For simultaneous gradient descent in exact arithmetic, they never do. Write $g=ab$ and let $L$ be either excess loss above, with $\beta=1$. A step of size $h$ gives

$$
a^+=a-h\eta_a bL'(g),\qquad b^+=b-h\eta_b aL'(g).
$$

Swapping the factors and their rates swaps the next two factors. Induction preserves the product. This compares the two rate schedules within each objective.

The continuous-time limit explains where the signal goes. Differentiate $D=a^2/\eta_a-b^2/\eta_b$ to get $\dot D=0$. Also $\dot g=-(\eta_a b^2+\eta_b a^2)L'(g)$. For the supervised loss, each example contributes $v[\sigma(1.2u+gv)-\sigma(1.2u)]$ to $L'(g)$. For the policy loss it contributes $g\sigma'(1.2u+gv)$. Both have the sign of $g$. Starting from 1, the product decreases to zero since a nonzero limit would keep the speed bounded away from zero.

With $(\eta_a,\eta_b)=(1/4,1)$, $D=3$ and the limiting encoder amplitude is $\sqrt{3}/2$. Reverse the rates and the encoder tends to zero. The prediction histories agree, yet the two hidden signals tolerate very different amounts of noise. At a nonzero amplitude, even a tiny noiseless sign still carries the bit. The invariant describes gradient flow. Finite updates retain the swap symmetry but generally change $D$. This is a scalar application of [layer balance](https://papers.nips.cc/paper_files/paper/2018/hash/fe131d7f5a6b38b23cc967316c13dae2-Abstract.html).

<!-- EXPLORE:readers -->

##### A handwriting experiment with a failed prediction

We trained a 64-input network with 32 tanh units and ten digit logits. Then we distributed 98% of each training target uniformly over the five digits of the correct parity and the rest over the other five. In the frozen condition we updated only the output layer. To ask what survived, we fitted a fresh linear reader with an intercept to reproduce the old training logits from the adapted hidden states. No test labels entered that fit.

| Method | Parity accuracy | Parity log loss in nats | Raw digit accuracy | Digit accuracy after refit |
|---|---:|---:|---:|---:|
| Original model, group probabilities by parity | 98.91% | 0.030 | 97.82% | — |
| Full SFT | 91.29% | 0.207 | 36.35% | 78.64% |
| SFT with frozen hidden layer | 92.46% | 0.199 | 27.05% | 97.82% |

**What surprised us.** We predicted at least 80% median digit recovery after full tuning. Only two of ten seeds reached it. The old head itself scored 17.76% on the changed hidden states. Refitting recovered a great deal, yet left a gap. The frozen model gave the worst raw digit answers and the best recovery among the adapted models. Ranking hidden damage by the visible answer would have reversed the conclusion.

**Which model would you ship?** If the only new request is parity and you know the mapping, add the original odd probabilities. That costs no training. Even smoothing the grouped probabilities toward the prescribed target gave 98.91% parity accuracy and 0.048 nats. These are parity metrics. A requirement to hide within-parity preferences would call for a separate output rule, such as distributing each group mass uniformly.

These are medians over ten starts on one shared image split, 1,200 training and 597 test examples. No exact image occurred on both sides. Writer independence was not established. The experiment re-splits [scikit-learn's copy](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) of the [UCI handwritten digits](https://doi.org/10.24432/C50P49) by Alpaydin and Kaynak. It measures supervised adaptation in a small network. The RLHF discussion above is a mathematical comparison. [Run the experiment and inspect its controls](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs).

##### Two traps for a hidden-state audit

**A failed reader.** On $x\in\{-2,-1,1,2\}$, the state $(1,x^3)$ is invertible in $x$. A linear reader of that state predicting $x$ has minimum total squared error $72/65$. A cube-root reader has zero. An earlier tap carrying $x$ would also solve it. A better tap can therefore reveal a limitation of the reader. To certify erasure of a randomized bit on a finite deterministic domain, check that both values produce identical states for every fixed context at a complete cut, including any skips, cached states and accessible input.

**A false sample size.** Six independent entities give 15 pair comparisons. Suppose the observed ranks are $(2,1,4,3,5,6)$ against a fixed ascending order. There are 13 concordant pairs. Calling those pairs independent gives a one-sided binomial tail of $121/32768\approx0.00369$. Under a null in which all six ranks are exchangeable, exactly 20 of 720 permutations have at most two inversions, giving $0.02778$. At a 1% cutoff the decision changes. The comparisons share entities. Freeze the independent unit, tie rule and allowed permutations before fitting.

### Checking the evidence

The handwriting test used 597 images. How many independent writers did those images represent? That is the number we need if we want to know how the result travels to a new writer.

Four cases from the project show how a measurement can give a misleading answer.

1. **Row-splitting instead of entity-splitting (`40.6×` illusion):** Splitting child transactions instead of parent customers on pure noise (`REL-PARENT-06`) produced a fake validation MSE of **`0.0246`** vs. true unseen-parent MSE **`1.000`**!
2. **Mandatory low-rank distillation (`95%` signal loss):** On a genuinely *dense* isotropic quadratic signal $Y = (\|Z\|^2 - d)/\sqrt{2d}$ ($d = 40$, `NEURAL-DISTILL-04`), Eckart–Young proves **every rank-$r$ distilled formula loses at least $1 - r/d$ variance**: forcing rank-2 distillation crashed $R^2$ from **`0.9974 → 0.0478`**, throwing away a real discovery!
3. **The Wrong-Denominator Trap (`2,040` vs. `4,096`):** In our early GGUF calibration probes, nominal calibration logs reported `4,096` input tokens across 8 windows of length 512. Auditing exact top-1 agreement fractions (`1797/2040 = 88.088%`, `1821/2040 = 89.265%`) revealed that `llama-perplexity` scored only the second half of each window: **`8 × 255 = 2,040` scored positions** — meaning `P99` KL was controlled by just **~20 extreme tokens** across only **8 context windows**. Treat the windows as independent only if their sampling supports it.
4. **The `BF16` Sub-ULP Precision Illusion (`~450×`–`~890×` fake signal!):** During our 3-way factorial causal-cut experiment on `Qwen/Qwen3.8-27B` (`EXT-13`), evaluating a small single-token perturbation ($\sim 0.004$/element) across a `104 × 5120` suffix in raw `BF16` — where 1 ULP near unity is **`~0.0078125`** — gave `‖mlp_u - mlp_s‖ = 0.677` in a zero-perturbation comparison. Changes in reduction order are a possible source of the discrepancy. See [PyTorch’s numerical accuracy notes](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html). That noise spuriously inflated our sanity gate (`Gate 3 = 1.34`) and faked a massive non-additive interaction (`I = 1.34`). Switching the 4-layer measured core to **FP32** (keeping exact BF16 prefix states) immediately dropped `Gate 3` **`~450×`** on `M_9` (`1.34 → 0.0030`) and **`~890×`** on `M_8` (`1.34 → 0.0015`), and collapsed the fake interaction to `8.3 × 10⁻⁶`!

#### Exact Mathematics Built From Basics

##### The Four-Certificate Discovery Protocol
Freeze the candidate list and the analysis before examining independent confirmation data. Conditional on discovery, the confirmation tests then address a fixed list. Correct for the claims tested on confirmation, regardless of how many models were tried on discovery.

1. **Quarantine at the True Deployment Unit BEFORE Looking:** Partition entities (customers, documents, subjects — NEVER child rows!) into **Discovery**, **Confirmation** (multi-environment), and **Untouched Shifted Deployment**.
2. **Search inside Discovery.** Fit whitening on training folds, using $\widehat\Sigma^{-1/2}$ on supported directions and regularizing small eigenvalues if necessary. For a cross-fitted residual product $(Y-F(B))(A-H(B))$, let $A$ be the probe and set $f_0=\mathbb E[Y\mid B]$, $h_0=\mathbb E[A\mid B]$. Conditional on independent fitted functions, the change in expectation from replacing the true means is $\mathbb E[(F-f_0)(H-h_0)]$, bounded in magnitude by $\|F-f_0\|_2\|H-h_0\|_2$. Freeze a slate of $Q$ candidates, keeping dense models eligible alongside distilled probes.
3. **Audit Frozen Candidates Across Four Gates:**
   - **Gate I (Matched-Baseline Novelty):** Test residual prediction on matched-baseline pairs ($B_1 = B_2$, where baseline underfitting cancels identically).
   - **Gate II (Directional Concordance).** For independent Bernoulli comparisons sharing one success probability, require a one-sided Clopper–Pearson lower bound above 50%, adjusted for the frozen candidate count. For overlapping pairs use the independent entities and a justified randomization or clustered analysis. Define the treatment of ties in advance.
   - **Gate III (Cross-Environment Stability):** Confirm consistent direction across distinct environments.
   - **Gate IV (Untouched Shifted Utility):** Verify practical gain on the locked shifted split. Across `666` Clopper–Pearson endpoints in our validation suite, this protocol certified real signals (`51/51` exact, `46/46` empirical, vetoing `dense-Q/rank2` at `LCB = 0.495 < 0.50` while passing `dense-Q/full` at $R^2 = 0.9974$) and passed **`0/18`** pure-null controls!

##### Reporting Hygiene Standards (Applied Throughout Parts V–VI)
- Always log the **exact scored-position denominator** and independent clustering unit (e.g., sequences, not tokens) for bootstrap confidence intervals.
- Always name the **exact paired statistical test** (e.g., exact two-sided binomial sign test vs. Wilcoxon signed-rank test) alongside discordant win/loss counts.
- Once a locked confirmation split has been inspected and used to motivate a new hypothesis or algorithm version, **retire it as a historical certification suite** — never treat post-inspection tuning on the same split as fresh preregistered confirmation.

### Change one answer and keep the others

Suppose your handwriting model must now answer a question about the paper. **Did the writer use a lot of ink?** You still want to ask if a mark looks more like a 1 or a 7.

Here is a deliberately awkward interface. Keep the ten digit outputs. Let their total probability on odd digits mean *high ink*. Within the odd group, keep the old odds of 1 against 7, 1 against 9, and every other pair. Do the same within the even group. A product with room for a second output could simply keep the original digit head. The constraint lets us count exactly what we lose when we reuse an output.

##### What one extra number buys

Let $b_i>0$ be the original probability of answer $i$. Split answers into disjoint groups $g$, with old masses $B_g=\sum_{i\in g}b_i$. Give a new reader the job of predicting positive group masses $s_g$ summing to one. Leave the old conditional reader frozen. Return

$$
p_i=s_g\,b_i/B_g,\qquad i\in g.
$$

Dividing two entries cancels the new reader. Conversely, preserving every pair of odds in a group forces the probabilities to be proportional to the original ones, and their sum fixes the factor. This is the unique solution. It is a neural implementation of [Jeffrey conditioning](https://www.cambridge.org/core/books/abs/probability-and-the-art-of-judgment/conditioning-kinematics-and-exchangeability-1988/E06836F98796C52E0F49B0CB20868840). In logits, subtract the old group log-sum-exp and add $\log s_g$. Protect the whole path producing the old conditional scores. Freezing its last matrix while changing its input can still change the odds.

**Can you recover the original digit?** With the new ten probabilities alone, the old odd mass could have been 0.1 or 0.9. Either choice gives the same output if the two old conditional distributions and new gate are held fixed. Saving the old odd mass $B$ resolves that ambiguity. Divide each new group by its sum and multiply by $B$ or $1-B$. You recover the entire original distribution without knowing the true parity. This costs one real scalar per example for two groups, or you can recompute it if the old path remains available. Ten new probabilities plus one saved number take the same eleven slots as keeping the old ten probabilities and a separate ink output. Near zero, preserve log probabilities before rounding. A rounded zero can destroy this inverse.

##### Which part does training reward?

For a gold answer $i$ in group $g$, the log loss splits exactly.

$$
-\log p_i=-\log s_g-\log p(i\mid g).
$$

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

We predicted at least 75% ink accuracy and a gap of at most three percentage points behind full tuning. We met only the second condition, so the joint prediction failed. Simply adding a learned shift to the original odd logits also protected every conditional winner, but scored only 46.57% on ink. That reader had to work against the old parity odds.

**Follow-up after the miss.** We kept the gate training schedule and changed which features it could read. Centering uses training means only.

| Gate input | Ink accuracy |
|---|---:|
| Centered hidden units, 32 inputs | 63.74% |
| Same units duplicated, 64 inputs | 63.82% |
| Fixed random projection of centered pixels, 32 inputs | 88.44% |
| Scaled pixels without centering, 64 inputs | 70.18% |
| Centered pixels, 64 inputs | 98.49% |

**The largest warning is in the last two rows.** With a bias, subtracting a fixed mean changes neither the available affine functions nor the information in the pixels. The jump from 70.18% to 98.49% shows how much fitting can depend on coordinates under a fixed training budget. A poor result from a reader alone cannot certify erasure.

The original hidden gate reached 63.65% after ten times as many steps. Its 150-step score of 61.81% exceeded the median 52.44% expected if we shuffled ink labels within each true digit on the test set. A gate given just the standardized pixel sum reached 100%. On the follow-up fits, saving one old group mass restored every original digit decision. The largest absolute probability error was below $10^{-14}$.

**Design lesson.** Give the new question access to the layer where its evidence is easy to read. Keep the old conditional path fixed if those odds must survive. Compare against a direct rule and an ordinary separate head before spending more on training. Here we deliberately chose a pixel-based label. These follow-ups reuse one split. They do not establish erasure in the hidden layer or predict gains on language tasks. [Reproduce the experiment](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/conditional_digits.py).

#### How much loss buys a change of rank?

Take $q=(0.54,0.06,0.36,0.04)$ and divide it into consecutive pairs. Each winner has odds of nine to one. **Which winner is cheaper to dislodge?** The second. The same conditional gap is easier to overturn in a group with less mass. We can calculate exactly how much easier.

Here $q$ is any positive comparison distribution on a finite answer set, and $p$ is the new distribution. Write $D$ for KL divergence in nats. To translate the calculation into excess training loss, use the supervised target for $q$ in $D(q\Vert p)$, or the optimal tilted policy for $q$ in $\beta D(p\Vert q)$. Using the old model for $q$ instead measures change from that model.

For one group and one rival, the forward calculation is the mode-estimation boundary in [Jain et al., Appendix D](https://proceedings.mlr.press/v151/anand-jain22a/anand-jain22a.pdf#page=25). Here we ask how far several ranks can move at once, and in either direction of KL.

> **Theorem 14.1 · The cost of losing a rank.** Select disjoint groups of answers. In each selected group, let $a$ be its unique winner under $q$. Specify how many other entries $k$ must reach or exceed $p_a$, with $1\le k<|g|$. The value of $k$ can differ by group. Minimize over positive distributions satisfying all these demands.
>
> Sort each group's rivals from largest to smallest under $q$. Pool the winner with rival $k$. Visit rivals $k-1,k-2,\ldots,1$ in that order. Add a rival if its original probability lies below the current pool mean, recompute the mean and continue. Otherwise stop. Compute the pools separately for the two directions.
>
> For $D(q\Vert p)$ use the arithmetic mean $A_C$ in each pool $C$. For $D(p\Vert q)$ use the geometric mean $H_C$. The exact minima are
>
> $$
> \begin{aligned}
> \min_p D(q\Vert p)&=\sum_C\sum_{i\in C}q_i\log(q_i/A_C),\\
> \min_p D(p\Vert q)&=-\log Z,\\
> Z&=1-\sum_C\left(\sum_{i\in C}q_i-|C|H_C\right).
> \end{aligned}
> $$
>
> Replace each pooled entry by its mean and leave every other entry alone. In the geometric case divide **all** entries by the same $Z$. These distributions attain the bounds.

**First place.** With $k=1$ only the winner $a$ and runner-up $b$ enter the pool. Their contribution to $1-Z$ is $(\sqrt{q_a}-\sqrt{q_b})^2$. In the opening example these contributions are 0.24 and 0.16. For both winners to lose their strict lead costs at least $-\log(0.60)\approx0.511$ nats in the reverse direction. Adding two separately normalized costs would give the wrong answer. [Chapter 17](https://localsymmetry.github.io/hidden-information-book/ch17.html#4-two-essential-failure-laws-every-practitioner-must-know) uses the forward case to explain how a model with better average fidelity can lose multiple-choice accuracy.

**A budget for lost winners.** To lose a strict lead in at least $m$ groups, choose the $m$ cheapest arithmetic costs in the forward direction. In the reverse direction choose the $m$ smallest deficits, add them, subtract from one and take the negative logarithm. This works because every group contributes a nonnegative amount and the final function increases with the total deficit. The two directions need not select the same groups.

**Try a deeper rank.** For $q=(9,4,1)/14$, require both rivals to catch the winner. The arithmetic mean of 9 and 1 is 5, so 4 joins the pool. The optimum is uniform. The geometric mean is 3, so 4 stays outside. Normalizing gives $(3,4,3)/10$. The first answer ties for last. If both rivals must strictly beat it, move an arbitrarily small mass from the first to the last. The same cost is then an infimum.

<!-- PROOF_START: Why the recipe is optimal -->

**Proof of Theorem 14.1.**

**Choose the rivals.** If $q_i\ge q_j$ for two rivals but $p_i<p_j$, exchange their new probabilities. The forward loss falls by $(q_i-q_j)\log(p_j/p_i)$ and the reverse loss by $(p_j-p_i)\log(q_i/q_j)$. Both are nonnegative. This rearrangement leaves the number catching the winner unchanged. Thus it suffices to impose $p_i\ge p_a$ on the first $k$ rivals.

**Check feasibility.** Work with $q_i$ for the arithmetic calculation and $\log q_i$ for the geometric one. Each newly admitted rival lies below the old mean but at least as high as the previously admitted rivals. The new mean stays above them all. On stopping, the remaining required rivals are already at or above the mean. Rescaling everything by the same positive number preserves all comparisons.

**Check optimality.** Call the constructed distribution $p^*$. Both objectives are convex in $p$ since their second derivatives along coordinate $i$ are $q_i/p_i^2$ and $1/p_i$. It is enough to show that the gradient at $p^*$ has nonnegative dot product with $p-p^*$ for every feasible $p$ with the chosen rivals. We may subtract any constant from all gradient entries since both distributions sum to one.

Subtract $-1$ for the forward direction and $1-\log Z$ for the reverse. Outside the pools the remaining weights vanish. Inside each pool they are $w_i=1-q_i/A_C$ or $w_i=\log(H_C/q_i)$. They sum to zero and are nonnegative on the pooled rivals. Since $p^*$ ties everyone in that pool,

$$
\sum_{i\in C}w_i(p_i-p_i^*)=\sum_{i\in C\setminus\{a\}}w_i(p_i-p_a)\ge0.
$$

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
> $$
> \left|\widehat{f_i-f_j}-(f_i-f_j)\right|
> \le \frac{4h(k-h)}{k}\,\varepsilon,
> \qquad h=(i-j)\bmod k.
> $$
>
> This is a bound for a specified pair. The errors attaining it may differ from pair to pair.

**Do it by hand.** Subtract the two score rows in answer order. Remove the mean of that difference. What remains is $d_i=b_i-b_{i-1}$. Choose an arbitrary starting value for $b_0$, add $d_1,d_2,\ldots$ in sequence and subtract the reconstructed effects from $x$. Center the result to remove the arbitrary constant.

Here $d=(6,-12,6)$. Starting at zero gives $(0,-12,-6)$ for the position effects. Subtracting those from $x$ gives $(6,8,4)$. Centering gives **$(0,2,-2)$**, so **5 wins**. No answer key was used to compute that ranking.

<!-- PROOF_START: Why a single cycle works and how large the error can be -->

**Proof of Theorem 14.2.** In original answer order, $x_i=f_i+b_i+c$ and $y_i=f_i+b_{i-1}+c'$. The cyclic differences of $b$ sum to zero. Hence the mean of $x-y$ is $c-c'$, and the centered differences recover $b$ up to one constant. A permutation with several cycles leaves one free constant per cycle. In that case cross-cycle comparisons require further information.

Walk from $j$ to $i$ in the positive direction. Let $I$ contain the $h$ indices visited after leaving $j$, including $i$. The estimate is

$$
x_i-x_j-\sum_{r\in I}(x_r-y_r)+\frac{h}{k}\sum_r(x_r-y_r).
$$

In the $x$ row, the coefficient is $-1+h/k$ on the $h$ indices obtained by replacing $i$ with $j$ in $I$, and $h/k$ elsewhere. In the $y$ row it is $1-h/k$ on $I$ and $-h/k$ elsewhere. Each row has absolute coefficient sum $2h(k-h)/k$. Multiply their sum by $\varepsilon$. Giving every error the sign of its coefficient and magnitude $\varepsilon$ attains equality.

<!-- PROOF_END -->

**How to use the bound.** With four options, the score difference between opposite seats can move by $4\varepsilon$. If a recovered winner leads each rival by more than its respective bound, that winner survives every allowed perturbation. If you lack a defensible error bound, collect another order. Any two observed rows admit an exact fit with this single cycle. Fitting them perfectly supplies no evidence for additivity. For $k\ge3$, predict the centered scores for an unused permutation and measure the discrepancy. With only two options every order is already used. A separate test is then essential. Related work on selection bias includes [Zheng and colleagues' PriDe](https://arxiv.org/abs/2309.03882).

##### When reward encourages a position effect

[Zeng et al., §4.1.2](https://openreview.net/notes/edits/attachment?id=VJ78wIm5pm&name=pdf) use this binary cancellation in pairwise ranking. For two options, write the logit advantage of the correct answer in the two orders as $s+b$ and $s-b$. A strict win in both requires $s>|b|$. An order-averaged win requires only $s>0$. A change from $(s,b)=(1,2)$ to $(1,0)$ repairs the first measure while leaving the second unchanged.

Let $p$ and $q$ be the two probabilities of choosing correctly, obtained by applying the logistic function to these margins. For two independent choices use the reward

$$
R_w=(1-w)(p+q)/2+wpq,\qquad 0\le w\le 1
$$

in expectation. Here $w$ is the share of reward placed on the pair. The first term pays for each success. The second pays for getting both right. With $t=e^s$ and $D=1+2t\cosh b+t^2$, substitution gives $R_w=((1-w)t\cosh b+t^2)/D$. Differentiating at fixed $s$ gives

$$
\frac{\partial R_w}{\partial b}
=\frac{t\sinh b}{D^2}\left[(1-w)-(1+w)t^2\right].
$$

If the content margin is negative, the ordinary mean reward can rise as the model leans harder on a position. It rescues one of two likely mistakes. Giving half the weight to joint success moves the threshold from $0$ to $-\log(3)/2$. Below that new threshold the incentive still exists. Pure joint reward favors smaller $|b|$ for every finite margin and nonzero $b$.

**Check the scope.** This derivative isolates one reward term with the content margin held fixed. A KL penalty and shared network weights can change the training direction. Even a large increase in strict wins cannot establish that the network learned mathematics or pruned neurons. Record both margins, then test on new problems in a different format. [Run the arithmetic](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/cyclic_readout.py).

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

$$
P_t(s,y)=\sum_{i:v_i=y}\frac{\exp(w_s^\top h_i)}{\sum_{j\text{ in span }t}\exp(w_s^\top h_j)}.
$$

Both sums run over eligible letter positions in that span. Starting from a one-hot row $e_x$, predict with $e_x P_1 P_2$. The intermediate row $e_x P_1$ is available for inspection, substitution or reuse. The input $x$ enters this head only after the tables have been encoded. The second table's keys may still contain information about the first table because the encoder is causal.

For a fixed start, swap two first-table keys while the visible letters $u,v$ stay in their original slots. Their attention weights $a,b$ trade places. The change in the final distribution is exactly

$$
(a-b)\big(P_2(v,\cdot)-P_2(u,\cdot)\big).
$$

This separates two reasons an intervention can fail. The first reader may give both slots the same weight. The next reader may give both letters the same consequence. Test the two factors separately.

##### How much room does the message need?

Fix the tables. Suppose every one of $n$ starts has a different correct destination. Number the destinations by their correct starts. A message with $r$ possible symbols has an encoder $H$ with $n$ rows and $r$ columns and a reader $R$ with $r$ rows and $n$ columns. Each row is a probability distribution. All dependence on the start must go through the message.

> **Theorem 14.3 · A nearly exact finite message.** With uniform starts the mean correct probability is at most $\min(1,r/n)$. Suppose $r=n$ and every diagonal entry of $HR$ is at least $1-\varepsilon$, with $0\le\varepsilon<1/2$. There is a permutation $\pi$ of the symbols such that, for every $i$,
>
> $$
> R_{\pi(i),i}\ge1-\varepsilon,\qquad H_{i,\pi(i)}\ge1-\frac{\varepsilon}{1-\varepsilon}.
> $$
>
> The encoder bound is sharp for every $n\ge2$.

<!-- PROOF_START: Why near-perfect answers force a code -->
Summing over starts gives $\sum_i (HR)_{ii}=\sum_m\sum_i H_{im}R_{mi}\le\sum_m\sum_i R_{mi}=r$. For the second assertion each diagonal entry is a weighted average of a column of $R$. Choose a row $\pi(i)$ attaining at least $1-\varepsilon$. A probability row cannot put more than half its mass on two different answers. The chosen rows are therefore distinct and exhaust all $n$ symbols.

Every other row puts at most $\varepsilon$ on answer $i$. Thus $1-\varepsilon\le H_{i,\pi(i)}+(1-H_{i,\pi(i)})\varepsilon$. Rearranging proves the claim.

For sharpness put $a=\varepsilon/(1-\varepsilon)$ and use

$$
H=\begin{pmatrix}1-a&a\\0&1\end{pmatrix},\qquad R=\begin{pmatrix}1&0\\\varepsilon&1-\varepsilon\end{pmatrix}.
$$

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

The learned head beat the separate-chat control by 30.9 percentage points, with a paired 95% bootstrap interval of 23.4 to 38.7 points. This exploratory comparison gives the head task training. The chat control received none. A parser is the simplest solution for clean tables.

**Did the native state transfer?** We selected block 30 from five candidates on 32 separate groups. A last-position transplant produced the desired crossed answer on 40 of 256 prompts. The cached identity control changed six predictions. Repeating the intervention with identical full-forward shapes reproduced every unpatched prediction and still gave 40 crossed answers. How many of those 40 responses actually changed? Hold the crossed target fixed and check the full-forward choices before and after the transplant. In 23 cases the decoder already gave that letter and kept it. In 17 it changed to that letter. Seven other answers changed away from it. The corresponding single-prompt chat test gave 39 crossed answers. With so few correct original pairs, these results give little evidence about how successful native computations work.

**Did the designed state transfer?** All 256 crossed answers were correct. Exchanging the relevant first-table key with the key at the next letter's output slot redirected all 256 answers as predicted. An irrelevant exchange preserved all 256. Across every start in the 256 fixed contexts the smallest probability of the correct final answer was 0.9482. Theorem 14.3 guarantees at least 0.9453 mass on the corresponding internal symbol. We then checked those symbols against the actual intermediate letters. They agreed in all 2,048 cases.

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

Could a better choice of positions rescue every pair? In the second complete grid, we advanced **both** donor letters by one and tried every subset again. Eight of 16 pairs had no successful subset, even if an oracle could choose a different one for every pair. Copying just the newline recovered both letters on all 16 pairs. The joint shift preserves equality, so every edit gave the original comparison. Why exactly eight failures? Write the original letters as $a,b$ and the new first letter as $c$. The target flips the comparison in four cases with $a=b$ and four with $c=b$. These sets are disjoint because $a\ne c$. Comparing the reported letters outside the decoder repairs all eight failures for the newline edit.

Across the two grids, a short rule reproduces every top choice. Let $a,b$ be the original letters, $c,d$ the donor letters, $u$ the newline switch and $v$ the last-position switch. The first choice selects $a$ or $c$ by $u$. The second selects $b$ or $d$ by $v$. The comparison selects “$a=b$” or “$c=d$” by $v$. Check that against [all 12,288 recorded choices](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/boundary). How far does this rule travel? The four failures of mask 3 to preserve the second letter in the matched confirmation all occurred in the reverse order. The rule describes these two grids of choices only.

The distinction matters when we design a network. If we transfer a fact, which derived answers must we recompute? [Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#which-facts-can-we-move-separately) turns this question into a rank calculation for a specified class of linear edits.

#### What does the signal carry?

The first notebook says *A is red, B is blue*. We ask for A. The second says *A is gold, B is green*. We ask for B. We take a small part of the second computation and give it to the first.

**Which color would convince you that you moved the address?** Blue. The first notebook has never associated B with green. Green would fit moving the chosen answer. Gold would fit moving the table while leaving the question alone. Moving both the table and the question would also give green. Red could mean the edit did nothing. One example separates four predictions because we arranged for all four colors to differ.

Goodfire's Shilov and colleagues found seven neurons involved in copying. They measured the effect of keeping subsets of those neurons. That gives us a particular group to try. We used the four predictions below on a different model. Testing this particular Llama group remains open. In a real model compare each edit with all four ordinary runs. If the model gives two ordinary runs the same distribution, that example cannot separate those two explanations.

Try an earlier cut too. Store the edited notebook **before** revealing the question. Ask for A, for B and for an unrelated fact in separate continuations from that same state. A faithful edit must give the right changes and leave the right things alone. Ma and colleagues already use later questions to find reusable interfaces. We will use the set of questions to ask when the evidence forces a particular conclusion.

##### How many questions separate the explanations?

For each proposed explanation, write one row of predicted answers to the available questions. To distinguish two rows we must choose a column where they differ. A smallest fixed test panel is therefore a minimum hitting set on these sets of columns. If up to $t$ answers can be wrong, every pair must differ in at least $2t+1$ chosen columns. Otherwise one can split their differing columns into two groups of size at most $t$, leaving a possible observation within $t$ errors of either row. In the other direction the triangle inequality rules this out. This is [Theorem 5.1](https://localsymmetry.github.io/hidden-information-book/ch05.html) with questions as measurements. If up to $s$ chosen answers can also be missing, require $2t+s+1$ differences.

[Try four questions in the switchboard lab.](https://localsymmetry.github.io/hidden-information-book/labs/probes.html) Imagine two switches in series. Each permutes three tracks numbered 0, 1 and 2. Call the permutations $A$ and $B$. We control the starting track $s$ and can insert a bridge $b$ between the switches. We see only the final track $B b A(s)$.

| Bridge | Start | Distinct answer lists so far |
|---|---:|---:|
| Straight | 0 | 3 |
| Straight | 1 | 6 |
| Swap 0 and 1 | 0 | 18 |
| Swap 1 and 2 | 1 | 36 |

The first two answers determine the whole permutation $Q=BA$. For each remaining answer, apply $Q^{-1}$ to the track we saw. That tells us what $A^{-1}bA$ does at one point. A swap of two out of three tracks is determined by its action on a single point, even when that point stays still. The first swap tells us where $A$ sends a track to 2. The second tells us where it sends a track to 0. The third track is forced. Now $B=QA^{-1}$. Three questions could never distinguish 36 pairs because $3^3=27$.

##### What makes a code travel?

Put six switches on a ring. Each stores one of six symbols. A writer can see all six switches when it writes those symbols. Only afterwards do we choose two neighbors, in order. A single reader gets their two symbols and must give all four answers. No switch names, positions, original input or other memory reach it. Could the writer and reader agree on a private convention for each pair of neighbors?

> **Theorem 14.4 · A shared code from overlapping questions.** Take an alphabet of $n\ge 2$ values and exactly $n$ available code symbols per site. Each ordered value pair has its own fixed, distinct target transcript. A deterministic reader sees only the two selected codes in order. The codes are fixed before the query. Suppose we can sample a path of two edges in one world, with the same stored codes throughout, so that each edge together with its world has the evaluation law and the three consecutive true values are jointly uniform on $n^3$ triples. Let $e$ be the probability of any error in an edge's transcript.
>
> If $e<1/n^2$, there is one permutation $g$ from values to symbols. On **every** symbol pair $(g(a),g(b))$ the reader gives the transcript for $(a,b)$. Some sites may still be written incorrectly.

<!-- PROOF_START: Why the middle switch must mean the same thing twice -->
Every target occurs with probability $1/n^2$. Missing even one costs too much. The reader has just $n^2$ possible inputs, so it is a bijection onto the target transcripts. Write $(u(a,b),v(a,b))$ for the input that yields the transcript for $(a,b)$.

Take the consecutive values $A,B,C$ on the sampled path. Whenever both answers are correct, the same stored middle symbol satisfies $v(A,B)=u(B,C)$. The probability of disagreement is at most $2e$.

Condition on $B=b$. The two symbols are independent. If $v(\cdot,b)$ varies, even its most frequent output occurs at most $n-1$ times among $n$ possibilities. Disagreement conditional on this $b$ is at least $1/n$. And there cannot be just one varying slice. By bijectivity every second symbol occurs exactly $n$ times in the full table. Constant slices each consume a multiple of $n$ occurrences, leaving a final slice that must itself be constant. Thus any variation costs at least $2/n^2$ overall, a contradiction.

The same proof applies to $u(b,\cdot)$. If the two constant values for one $b$ differ, this costs $1/n\ge 2/n^2$. Hence they agree for every $b$. Call that common value $g(b)$. Bijectivity makes $g$ a permutation.
<!-- PROOF_END -->

The strict inequality matters. Use correct codes and change the reader's answer at exactly one input. The error is $1/n^2$. A full transformer can also escape the theorem by reading a position, another cache slot or a real number carrying more than $n$ possible values.

**A prediction on new data.** On the six-switch ring, sample a random neighbor in either direction, independently of the stored values. For the path in the theorem keep walking in the same direction. Once the reader is identified, mark the switches with incorrect codes. A pair fails precisely when it touches a mark. On *any* new distribution of worlds, the error on uniform pairs two steps apart is at most $4/3$ times the error on uniform neighbors **on those same worlds**.

<!-- PROOF_START: Counting pairs touched by a mark -->
For $0<k<6$ marks in $t$ circular runs there are $k+t$ failed neighbor edges. At distance two at most $\min(2k,6)$ edges fail. This gives the claim for $k=1,2,4,5$ and for $k=3$ with at least two runs. Three consecutive marks contain a distance-two edge, so at most five such edges fail, against four neighbor failures. Zero and six are immediate. Two adjacent marks attain the factor $4/3$. Both orientations double every count. Average the pointwise bound over worlds.
<!-- PROOF_END -->

What if we train with just one partner per switch? For each matched pair, exchange the symbols if both belong to a fixed set of two symbols. The reader undoes the same exchange. Every familiar pair is correct. For independent uniform values a local label is right $17/18$ of the time. Yet take two switches from different pairs whose true values are the two distinct special symbols. The reader can succeed only if **both** old partners supplied the opposite special value. That happens with probability $1/36$.

##### What can no question settle?

Here are two different circuits that agree on every question. For ordinary examples let $U=T=V=a$ with $a$ a sign. A question supplies a second sign $q$. Each circuit has a branch $D$ that is always zero in ordinary use.

$$
D_A=U-V,\quad Y_A=q(T+D_A),\qquad
D_B=T-V,\quad Y_B=q(U+D_B).
$$

Even if we replace any or all of the three stored signs, both answers equal $q(T+U-V)$. No adaptive sequence of replacements and questions at this cut can identify the circuit. Equal histories give the same next observation by substitution. With equal prior odds a forced guess is right half the time.

Now flip $U$, hold the **internal branch** $D$ at zero and ask with $q=1$. Circuit A gives $a$. Circuit B gives $-a$. We gained access to one more place to intervene. The question became answerable.

This separates three claims a feature description can blur. We can read a fact, use an edit to change an answer, or show which route an ordinary computation takes. Each needs its own evidence. The [twelve probes and their controls](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Probes.md) include a harder version where every small set of coordinates even has the right distribution after the misleading edit.

### Can the same neurons explain and move an answer?

The prompt lists O and M. We ask for entry 2. The model answers M. A second prompt lists H and N and asks for entry 1. The same model answers H. If a group of neurons explains the M, what happens when we give it the values it had while answering H?

**It still answers M.** We can see why this was a serious candidate. In one run on Qwen3-4B, we found 66 neurons across layers 21 through 28. At the last prompt position we tried three edits, leaving the rest of the model running. The table shows how far each next-token distribution moved from the original. Smaller KL divergence means a closer match.

| What ran inside those layers | KL in nats | Required by the community test |
|---|---:|---:|
| Everything except the 66 neurons | 1.139 | At least 0.7 |
| Only the 66 MLP neurons, each computing its new value | 0.019 | At most 0.2 |
| No MLP neurons | 9.317 | At least 0.7 |

Now silence the same surrounding neurons but force all 66 survivors to the **original M run's own recorded values**. KL jumps to 1.031. Even the top token changes. We had allowed the later neurons to respond to the earlier edits. Playing back a recording took that freedom away. When we leave the surrounding neurons active and write the H run's values, KL is only 0.00061 and M stays on top.

That example came from a follow-up on two of 1,024 copying prompts. They yielded nine overlapping intervals that passed the community tests. With the rest of the model active, switching both the table and the question moved the answer in zero of the nine. The nine intervals share just two inputs. We cannot use them to estimate how often this happens across a model.

**The distinction can be exact.** Suppose two neurons both hold a sign $x$ and the reader also has access to $x$ through another path. Let $s$ be their average. One reader uses $s$. Another uses $x|s|$. When we zero any subset of the neurons, the two readers agree. When both neurons receive the opposite sign, the first reader changes its answer and the second keeps its answer. The [construction and proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/community/Transfer.md) give the logits and show that both readers pass the three numerical tests.

**How did our alternatives fare?** We adapted Shilov and colleagues' procedure to a smaller study. We kept each group's size in each layer fixed and tried choosing its members again, using either positive contributions to the original prediction or contribution magnitudes. On 1,536 new WikiText excerpts, we gave all three methods the same 2,542 eligible prompt and group pairs. Unscreened prompts still count in the denominator.

| Expanded search, twelve groups per method | At least one layer | At least four | At least twelve |
|---|---:|---:|---:|
| Original community method adapted to Qwen | 4 | 3 | 1 |
| Signed reselection | 6 | 4 | 0 |
| Absolute reselection | 6 | 4 | 0 |

The two extra prompts fall short of our required gain. When each method chose its own eligible pairs, the signed method covered 13 prompts and tried nearly four times as many pairs as the original. With just the paper's six clustering resolutions, all three methods scored zero under both the paper's one-hit screen and the released code's two-hit screen. Our model, discovery sample and layer range differ from Goodfire's. The [experiment and records](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/community) separate these results from a test of their particular Llama neurons.

**Try this on a circuit you find.** Take its strongest passing interval. Let its surviving neurons compute. Then replay their recorded values. Then supply a different answer's values with the rest of the model active. Write down three predictions before running the edits. The first test asks whether the group can do the work in a changed network. The last asks whether you can move the answer with it.

#### Where was the letter?

Giving the 66 neurons the values from the H prompt left the answer at M. What happens if we give them **the same values on every prompt**?

Here is one of the cards we gave Qwen3-4B.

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

We fitted a linear classifier to the 66 unedited activations from one question format and tested it on another, then reversed the roles. On displays containing both candidate letters, it picked the right one **175 times in 256**. We also gave the model another prompt's values while keeping its other neurons active. The donor letter won **0 of 2,048** swaps between opposite answers. A different set of 128 coordinates moved the answer 459 times in that test. The choice of coordinates mattered.

Now silence the surrounding neurons again. On a fresh set of 512 prompts we asked for the correct top token **and** a next-token distribution within 0.2 nats of the original by KL divergence. Silencing all the MLP coordinates in the interval left 6 successes. Writing one fixed recording selected on earlier data raised that to **147**, covering 23 different letters.

The space on the card suggests a simpler check. On a separate sample of 512 prompts, how much of the change survives if we accept the same letter with a space?

| How we score the first token | −2.5 | +2.5 |
|---|---:|---:|
| Require the bare letter | 143 | 369 |
| Trim whitespace from the winning token | 400 | 369 |
| Sum the probabilities of each letter's spellings, then compare the 26 letters | 480 | 488 |

The first two rows grade the **same predictions**. A gain of 226 becomes a loss of 31. The last row asks which letter wins if we restrict the choice to capitals and combine spellings before choosing. On some prompts the preferred letter really did change.

We also tried keeping the other 65 numbers at **each prompt's own values**. We predicted that letting coordinate 138 recompute under suppression would improve the trimmed score. It fell from 459 to 401, even as exact hits rose from 5 to 401. Among the 26 letters the count went from 501 to 502. With the surrounding network intact, changing that coordinate to either fixed value changed none of the 512 top choices.

[Try the recorded drawer experiment](https://localsymmetry.github.io/hidden-information-book/labs/feature-role.html). Compare K and H as you change the request. Then leave the request alone and change the coordinate. How much probability goes to the bare letter H?

##### How many answers can a recording leave undecided?

Here is a small version you can do on paper. Each row is a prompt. A tick means that substituting that column's recording lets the model answer the row correctly.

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

Allow an oracle to choose a recording for each row, possibly at random. The observer knows the rule and sees only the chosen recording. If the observer's best guessing accuracy may be at most $g$, the largest fraction of successful rows is

$$
S^*(g)=\min\{C/(2m),\,g+M/(2m)\},\qquad 1/2\le g\le 1.
$$

At chance in our table this gives $1/2+1/4=3/4$. Each matched pair lets us keep one extra success without giving away which answer was requested.

<!-- PROOF_START: Why a maximum matching gives both bounds -->

By the bipartite matching theorem a set of $M$ rows meets every edge. Remove those rows. Each column now has successful rows of at most one answer, so the observer can guess that answer. Success outside the removed set costs at most $g$ in total probability. The removed rows add at most $M/(2m)$. Only $C$ rows can ever succeed.

Conversely give each matched pair a shared successful recording. Among the remaining rows, pair as many solvable rows as possible with opposite unsolvable rows, then pair the leftovers across answers. Each pair shares a recording that solves at least one member whenever possible. A pair of remaining solvable rows has no common tick, so it loses one success. If the remaining solvable counts are $a,b$ on sides of size $m-M$, there are $\max(0,a+b-(m-M))=\max(0,C-m-M)$ such losses. Every recording is equally likely for each answer. Switching a failed row to a successful recording raises success by $1/(2m)$ and raises optimal guessing by at most that much. Randomize the last switch for a fractional budget.

<!-- PROOF_END -->

In the Qwen experiment, replacing the whole residual stream entering layer 29 made all 512 prompts solvable. We required chance guessing separately in each of 64 groups of eight. Their matchings contained 164 pairs altogether, allowing **256 + 164 = 420** successes. Using recordings of the 66 recomputed coordinates under suppression allowed only 208 successes even with unrestricted guessing. All 208 survived the chance constraint. Always ask how many rows were solvable in the first place.

[The complete account](https://localsymmetry.github.io/hidden-information-book/feature-roles.html) gives the graded version, the failed predictions, the scope of the Lean checks and the results on unfamiliar letters.

#### When This Works — and Where It Breaks
- **Strengths.** Explicit splits, a frozen candidate list and numerical controls make leakage and false discoveries easier to detect. A failed gate can reflect low power or an inadequate reader.
- **Limitations & Failure Boundaries:** (1) Strict sample splitting reduces training data available to Discovery; on tiny datasets ($N < 200$), cross-fitting helps estimation but cannot manufacture independent confirmation environments. (2) A small adjusted $p$-value supplies evidence against the specified null under the sampling assumptions. Assess stability with effect estimates, uncertainty intervals and replication across environments.

#### Practitioner Checklist & Next Bridge
- For a grouped answer, report group mass, conditional choices and the information needed to reconstruct the old answer.
- **Split at the entity/document level; log exact scored denominators; name every paired test.**
- **Add a zero-perturbation precision control (the precision audit’s `Gate 3`, distinct from Gate III above) whenever measuring small mechanistic effects in `BF16`/`FP16`.**
- *Next:* Armed with Part IV's experimental hygiene, we pivot in **Part V** from *finding* hidden information to **reshaping and compressing trained neural networks** — uncovering hidden coordinate symmetries, the `0.0004%` attention-sink quantization trap, and what happens when a Transformer loops over its own weights.

#### Sources and contributions for Chapter 14

**What we contribute.** Theorem 14.1 combines rival selection, separate arithmetic and geometric pools, global normalization and a correction for fixed group masses. Theorem 14.2 gives a two-pass reconstruction for a single cycle and the sharp error for each specified contrast, followed by a binary reward calculation. The book also contributes the four-gate workflow, the swapped-rate example and the digit and ink experiments, including failed predictions. Theorem 14.3 gives a sharp bound for a finite message. Our decoder experiment tests whether the predicted message actually transfers between prompts. The two-box experiment tests every subset of seven positions under two donor rules. Its exact choice description is confined to those grids. Theorem 14.4 derives a shared codebook from overlapping pairs at a tight alphabet size. The switchboard, partner transfer bound and twin circuits are exact constructions. Our [Qwen comparison](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/community) adapts the neuron community tests of Shilov and colleagues. We contribute the controlled transfer task, two ways to reselect members, and a comparison on the same eligible tests. Neither refinement established a reliable advantage. Priority for the quantitative statements is open.

The matching argument draws on [optimal transport and robust classification](https://proceedings.neurips.cc/paper/2019/file/02bf86214e264535e3412283e817deaa-Paper.pdf) and [privacy-preserving signals](https://kaihaoyang.com/wp-content/uploads/2024/09/Privacy-Preserving-Signals.pdf). The intervention questions build on [Shilov et al.](https://static.goodfire.ai/neuron-communities/neuron-communities-paper.pdf), [Gong et al.](https://arxiv.org/abs/2607.01940) and [the previous Qwen comparison](https://github.com/LocalSymmetry/hidden-information-book/tree/12b8fae242b26f95a9d2e5a00f23e0434de5a0c2/labs/community).

[Recorded examples and scoring rules](https://localsymmetry.github.io/hidden-information-book/records.html#qwen-and-the-four-row-problem). The proof for two answers assumes equal class sizes and allows randomized choices within a fixed menu of recordings.

##### Earlier and related work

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
- [LocalSymmetry / Gnomon (2026), NEURAL-DISTILL-04](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_neural_lab.json#L2314-L2350). The dense experiment reports shifted centered R² of 0.99741 and 0.04783. The full and rank-two fits here are numerical illustrations of the population bound. The earlier model-precision audits still need run-level records.

---

## Part IV Practice Problems & Worked Solutions

The exercises use the methods and sources in [Chapter 12](https://localsymmetry.github.io/hidden-information-book/ch12.html#sources-and-contributions-for-chapter-12), [Chapter 13](https://localsymmetry.github.io/hidden-information-book/ch13.html#sources-and-contributions-for-chapter-13), [Chapter 14](https://localsymmetry.github.io/hidden-information-book/ch14.html#sources-and-contributions-for-chapter-14). The numerical examples and worked solutions are Gnomon teaching materials.
### *Riccati Dynamics and Unequal Learning Times, SwiGLU Saddles, Experimental Hygiene Clinics, and Dense-Signal Walls*

These four exercises test both the exact differential equations of neural feature learning (Chapters 12–13) and the statistical/numerical forensics needed to prevent false discoveries (Chapter 14).

<!-- PROBLEM_START: 4.1 | ★ Computation | Riccati Dynamics and Unequal Learning Times & Coverage Regularization Floor -->
Two orthogonal quadratic modes with teacher eigenvalues $\alpha_1 = 1.0$ and $\alpha_2 = 0.25$ start from identical tiny initialization $c_1(0) = c_2(0) = c_0 = 10^{-4}$ under the Chapter 13 matrix Riccati gradient flow $\dot c_j = 2\alpha_j c_j - 2 c_j^2$, whose exact solution is
$$c_j(t) = \frac{\alpha_j c_0}{c_0 + (\alpha_j - c_0)e^{-2\alpha_j t}}.$$

**(a)** Compute the exact time $T_1$ at which dominant mode 1 reaches half-saturation ($c_1(T_1) = \alpha_1 / 2 = 0.50$), and compute **both** the exact value $c_2(T_1)$ (plus the fraction $c_2(T_1)/\alpha_2$ of mode 2 learned so far) AND the asymptotic formula $c_0^{1 - \alpha_2/\alpha_1}$.  
**(b)** Now compare two regularizers applied to the same system:
1. Ordinary weight decay $\lambda = 0.30$ (shifting growth rates to $\alpha_j - \lambda$): what happens to modes 1 and 2 as $t \to \infty$?
2. Coverage regularization $\frac{\gamma}{4}\|C - \tau I\|_F^2$ with $\gamma = 0.20, \tau = 1.0$ (steady state $C_\infty = \frac{D + \gamma\tau I}{1 + \gamma}$): compute the exact steady-state values $c_{1,\infty}, c_{2,\infty}$ and the universal coverage floor $\frac{\gamma\tau}{1 + \gamma}$.

<!-- SOLUTION_START: Show Worked Solution (Problem 4.1) -->
**(a) Exact Half-Saturation Time & Mode Starvation:**  
Setting $c_1(T_1) = \alpha_1 / 2 = 0.5$ yields $e^{-2\alpha_1 T_1} = \frac{c_0}{\alpha_1 - c_0}$, so
$$T_1 = \frac{1}{2(1.0)}\ln\!\left(\frac{1.0 - 10^{-4}}{10^{-4}}\right) = \frac{1}{2}\ln(9999) \approx \mathbf{4.60512}.$$
At $t = T_1$, $e^{-2\alpha_2 T_1} = \left(\frac{c_0}{\alpha_1 - c_0}\right)^{\alpha_2/\alpha_1} = (1/9999)^{0.25} \approx 0.1000025$. Substituting into $c_2(T_1)$:
$$c_2(T_1) = \frac{0.25 \times 10^{-4}}{10^{-4} + (0.25 - 10^{-4})(0.1000025)} = \frac{2.5\times 10^{-5}}{0.025091} \approx \mathbf{0.000996},$$
which is only **$0.40\%$** of $\alpha_2 = 0.25$! The one-line scaling law $c_0^{1 - \alpha_2/\alpha_1} = (10^{-4})^{0.75} = \mathbf{0.001000}$ matches to within `0.4%`.

**(b) Weight Decay vs. Coverage Regularization:**  
1. *Weight decay $\lambda = 0.30$:* Effective growth rates become $\alpha_1 - \lambda = +0.70 > 0$ (mode 1 survives at steady state $0.70$), whereas $\alpha_2 - \lambda = 0.25 - 0.30 = \mathbf{-0.05 < 0}$ — **permanently killing mode 2 ($c_2(t) \to 0$)!**
2. *Coverage regularization ($\gamma = 0.20, \tau = 1.0$):*
   $$c_{1,\infty} = \frac{1.0 + 0.20}{1.20} = \mathbf{1.000}, \qquad c_{2,\infty} = \frac{0.25 + 0.20}{1.20} = \mathbf{0.375}, \qquad \text{floor} = \frac{0.20}{1.20} = \frac{1}{6} \approx \mathbf{0.1667}.$$
   Mode 2 stays strictly above the universal measurement floor $1/6$ instead of being erased!
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 4.2 | ★★ Whiteboard Proof | SwiGLU Quadratic Escape, Fidelity Debt & Unit-Normalized Agreement -->
**(a)** *(Whiteboard proof, $\le 5$ lines)* Recall Chapter 12's exact Gaussian correlation for a SwiGLU neuron learning $H_3(w_*^\top X)$:
$$\mathcal{C}(u, v) = 3 c_2 \alpha z^2 + D_\sigma h z^3, \qquad \mathcal{J}(v) = -\mathcal{C}(u, v),$$
where $z = v^\top w_*$, $h = u^\top v$, $\alpha = u^\top w_*$, and $c_2 \approx 0.350845$ for SiLU. Parameterize the geodesic starting orthogonal to $w_*$ ($v_0 \perp w_*$) by $v(t) = v_0 \cos t + w_* \sin t$. Compute $\mathcal{J}'(0)$ and prove $\mathcal{J}''(0) = -6 c_2 \alpha$ (evaluating it numerically at $\alpha = 0.7$).

**(b)** **Fidelity Debt:** Suppose a hierarchical task requires chaining `6` imperfect parent transitions, each aligned at $\alpha_j = 0.7$. Compute the effective signal $\alpha_{\mathrm{eff}} = \prod_{j=1}^6 \alpha_j$ and the resulting sample-complexity penalty $\alpha_{\mathrm{eff}}^{-2}$.

**(c)** **Unit-Normalized Environment Agreement:** Verify that defining $P_i := S_i / \widehat{\mathbb{E}}_{e(i)}[S^2]$ forces $\frac{1}{n_e}\sum_{i\in e} P_i S_i = 1$ in every environment $e$. Then evaluate the invariant acquisition rate $C_{\mathrm{env}} = 1 - \bar\rho^2 + \lambda\operatorname{Var}_\omega(\rho_e)$ for two equal-weight same-sign environments $\rho_1 = +0.99$, $\rho_2 = +0.80$ at $\lambda = 0$ vs. $\lambda = 100$.

<!-- SOLUTION_START: Show Worked Solution (Problem 4.2) -->
**(a) Geodesic Curvature Proof:**  
Along $v(t) = v_0\cos t + w_*\sin t$ (with $v_0^\top w_* = 0$), we have $z(t) = \sin t = t + O(t^3)$ and $h(t) = (u^\top v_0)\cos t + \alpha\sin t = h_0 + O(t)$. Substituting into $\mathcal{J}(v(t)) = -3 c_2 \alpha \sin^2 t - D_\sigma h(t)\sin^3 t$:
$$\mathcal{J}(v(t)) = -3 c_2 \alpha t^2 + O(t^3).$$
Differentiating at $t = 0$ immediately gives:
$$\mathcal{J}'(0) = 0, \qquad \mathcal{J}''(0) = \mathbf{-6 c_2 \alpha} < 0 \quad (\text{whenever }\alpha > 0). \quad \square$$
At $\alpha = 0.7$ with $c_2 = 0.350845$: $\mathcal{J}''(0) = -6(0.350845)(0.7) = \mathbf{-1.47355}$ (matching Chapter 12's measured `-1.473551`!).

**(b) 6-Step Fidelity Debt:**  
$$\alpha_{\mathrm{eff}} = 0.7^6 = \mathbf{0.117649} \quad \Longrightarrow \quad \alpha_{\mathrm{eff}}^{-2} = 0.7^{-12} \approx \mathbf{72.25\times}$$
increase in samples at fixed variance and fixed signal-to-noise ratio (and if each rung drops to $0.5$, 6 rungs cost $4^6 = 4{,}096\times$!).

**(c) Unit Normalization & Same-Sign Boost:**  
Because $\widehat{\mathbb{E}}_e[S^2] = \frac{1}{n_e}\sum_{i\in e} S_i^2$ is constant within environment $e$:
$$\frac{1}{n_e}\sum_{i \in e} P_i S_i = \frac{1}{\widehat{\mathbb{E}}_e[S^2]}\left(\frac{1}{n_e}\sum_{i\in e} S_i^2\right) = \mathbf{1}.$$
For $\rho_1 = 0.99, \rho_2 = 0.80$ with $\omega = (0.5, 0.5)$: $\bar\rho = 0.895$ and $\operatorname{Var}_\omega(\rho_e) = \frac{1}{4}(0.99 - 0.80)^2 = \frac{0.0361}{4} = \mathbf{0.009025}$.
- At $\lambda = 0$ (ERM): $C_{\mathrm{env}}(0) = 1 - 0.895^2 = \mathbf{0.198975}$.
- At $\lambda = 100$: $C_{\mathrm{env}}(100) = 0.198975 + 100(0.009025) = \mathbf{1.101475}$ — a **`5.54×` increase in the coefficient** at the same sample size.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 4.3 | ★★★ Debugging Clinic | Forensic Hygiene Clinic: Three Silent Mirages -->
A lab notebook claims three discoveries. Diagnose the **exact quantitative failure** behind each one:

**(a) The Denominator Mirage:** A quantized LLM evaluation runs `8` context windows of `512` tokens (`4,096` input tokens total) using a perplexity harness that scores only the second half of each window (`255` next-token predictions per window). The report claims `"P99 KL over 4,096 tokens"` with standard errors computed as if all `4,096` tokens were independent. What is the **actual scored denominator**, how many individual tokens control `P99`, and what sampling assumptions would justify a window-level bootstrap?

**(b) The `BF16` Sub-ULP Mirage:** `BF16` stores `1` sign bit, `8` exponent bits, and **`7` explicit mantissa bits**, so the unit in the last place for $x \in [2^k, 2^{k+1})$ is $\operatorname{ULP}_{\mathrm{BF16}}(x) = 2^{k - 7}$. Compute exact $\operatorname{ULP}_{\mathrm{BF16}}$ at $x = 1.0$ and $x = 4.0$, and compare both to a mechanistic suffix perturbation of magnitude `0.004`. How could rounding affect a non-additivity measurement? Illustrate with a positive perturbation at each value under round-to-nearest.

**(c) The Unidentifiable Shortcut:** An engineer runs unit-normalized environment agreement (`C_env`) across three hospitals where a spurious scanner artifact correlates identically with disease ($\rho_1 = \rho_2 = \rho_3 = +0.95$), then deploys at Hospital 4 where $\rho_4 = -0.95$. How much does the environment penalty add to $C_{\mathrm{env}}$? What can you infer about deployment?

<!-- SOLUTION_START: Show Worked Solution (Problem 4.3) -->
**(a) Exact Denominator & Clustering Audit:**  
- Actual scored positions: $8 \times 255 = \mathbf{2{,}040}$ (eight fewer than half the claimed `4,096`).
- Extreme `P99` tail count: $0.01 \times 2{,}040 = \mathbf{20.4}$ tokens (just ~20 positions!).
- If the eight windows are independent samples, resample whole windows and treat uncertainty estimates from eight clusters cautiously. If windows share documents, resample independent documents or the higher-level sampling unit.

**(b) Exact `BF16` ULP Calculation:**  
- At $x = 1.0 = 2^0$: $\operatorname{ULP}_{\mathrm{BF16}}(1.0) = 2^{-7} = \frac{1}{128} = \mathbf{0.0078125}$.
- At $x = 4.0 = 2^2$: $\operatorname{ULP}_{\mathrm{BF16}}(4.0) = 2^{2 - 7} = 2^{-5} = \frac{1}{32} = \mathbf{0.03125}$.

A positive perturbation of $0.004$ is 51.2% of the upward spacing at $1$ and 12.8% at $4$. In BF16, rounding to nearest gives $1.004\mapsto1.0078125$ and $4.004\mapsto4$. Unequal rounding errors can survive subtraction in an interaction contrast. Run a zero-perturbation control and repeat the measured computation in FP32, where the upward spacing at $1$ is $2^{-23}$.

**(c) Observational Identifiability Ceiling:**  
Because $\rho_1 = \rho_2 = \rho_3 = 0.95$, the inter-environment variance is **$\operatorname{Var}_\omega(\rho_e) = 0$**! Hence $C_{\mathrm{env}} = 1 - 0.95^2 + \lambda(0) = 0.0975$ gets **zero lift** from the penalty. This statistic supplies no warning of the sign reversal. Other measured variables or assumptions might still identify the shortcut. A shifted validation environment could reveal the reversal directly.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 4.4 | ★★★★ Systems Challenge | Dense-Signal Distillation Wall & Entity-Split 4-Gate Protocol -->
**(a) The Dense-Signal Distillation Wall:** Suppose true data follow an isotropic quadratic signal $Y = \frac{\|Z\|^2 - d}{\sqrt{2d}}$ with $Z \sim \mathcal{N}(0, I_d)$ in dimension $d = 30$ (so $\operatorname{Var}(Y) = 1$, symmetric coefficient matrix $A = \frac{1}{\sqrt{2d}} I_{30}$). A team insists on distilling every discovered neural signal into a rank-$r = 3$ quadratic formula $\widehat Y = Z^\top B Z - \operatorname{tr}(B)$ ($B=B^\top$, $\operatorname{rank}(B) \le 3$) before certifying it. Using the Eckart–Young theorem ($\|A - B\|_F^2 \ge \sum_{j > r}\sigma_j(A)^2$), prove the **exact minimum variance lost** ($1 - r/d$) and the **maximum possible $R^2$** any rank-3 formula can achieve.

**(b) Independent Confirmation Protocol.** You are auditing a fraud-risk feature discovery pipeline on a dataset of `10,000` customers (`250,000` transactions) across `4` regional banks. After exploring freely on Discovery, you freeze $Q = 5$ candidate models (including both distilled probes and an undistilled dense MLP) and require Family-Wise Error Rate $\alpha = 0.05$ across Gate II. Specify: (1) the exact entity-split partition rule, (2) the Bonferroni per-candidate significance level $\alpha / Q$, and (3) how keeping the undistilled dense candidate eligible prevents the trap from part (a).

<!-- SOLUTION_START: Show Worked Solution (Problem 4.4) -->
**(a) Exact Eckart–Young Variance Floor:**  
For $Z \sim \mathcal{N}(0, I_d)$ and any symmetric matrix $M$, $\operatorname{Var}(Z^\top M Z) = 2\|M\|_F^2$. Writing the true signal as $Y = Z^\top A Z - \operatorname{tr}(A)$ with $A = \frac{1}{\sqrt{2d}} I_d$, its singular values are all equal: $\sigma_1 = \dots = \sigma_d = \frac{1}{\sqrt{2d}}$, so $\operatorname{Var}(Y) = 2\|A\|_F^2 = 2\cdot d\cdot \frac{1}{2d} = 1$.  
For any symmetric rank-$r$ approximation $B$, Eckart–Young gives:
$$\operatorname{MSE}(Y, \widehat Y) = 2\|A - B\|_F^2 \;\ge\; 2\sum_{j = r+1}^d \sigma_j(A)^2 = 2(d - r)\frac{1}{2d} = \mathbf{1 - \frac{r}{d}}.$$
Equality is attained by $B=P/\sqrt{2d}$ for any rank-$r$ orthogonal projector $P$. At $d = 30, r = 3$, **at least $1 - 3/30 = \mathbf{90.0\%}$ of variance is irreversibly lost**, capping *every* rank-3 distilled formula at **$R^2 \le \mathbf{0.100}$**!

**(b) Four-gate protocol**  
1. **Entity-level quarantine BEFORE looking:** Split strictly by **`customer_id`** (never transaction rows!) AND hold out at least one regional bank as the untouched shifted deployment split (e.g., 60% of customers across Banks 1–3 for Discovery; 40% across Banks 1–3 for multi-environment Confirmation; Bank 4 untouched for Gate IV).
2. **Bonferroni threshold:** With $Q = 5$ frozen candidates at $\mathrm{FWER} = 0.05$, require Clopper–Pearson lower confidence bound $> 0.50$ at per-candidate level $\alpha/Q = 0.05/5 = \mathbf{0.01}$ (99% confidence per candidate).
3. **Dense-signal protection.** Including the undistilled candidate gives a dense signal a chance to survive the audit. It still counts toward the five tests. Sampling variation can lead to a false rejection. The binomial calculation requires independent trials, so use separate customers for each pair or justify another test.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->
