# PART III — WHY NEURAL ACTIVATIONS SEE DIFFERENT SHAPES

This is the geometric centerpiece of the book. Every practitioner learns early to plug `ReLU`, `GELU`, `SiLU`, `Sigmoid`, `tanh`, or `SwiGLU` into a neural network — and hears folklore like *"ReLU avoids vanishing gradients"* or *"SwiGLU works better in LLMs."* Rarely is anyone shown the exact structural truth:

**Different activation functions literally observe different quotients of your data — and weight thresholds, outliers, and frequencies through completely different geometric filters.**

In Part III, we build the **General Activation Structure Theorem** from nothing more than dot products, even/odd decomposition, finite differences, integration by parts, and first-year calculus — always stating exact regularity hypotheses and counterexamples alongside every classification.

---

## Chapter 7 — ReLU, Sigmoid, and the Shapes They Can Detect
### *Parity Channels, Unoriented Lines, and Antipodal Pairs*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-7)

> **TL;DR — Diagnostic Card**
> - **Symptom:** A wide single-layer network with Sigmoid/$\tanh$ completely misses a symmetric ring pattern, while an equally wide bias-free ReLU network completely misses a radial shift along a ray.
> - **Hidden Cause:** Subtracting $\phi(0)$ splits every activation into a constant mode, an even channel $f_+$, and an odd channel $f_-$. Sigmoid/$\tanh$ have $f_+ \equiv 0$ (blind to even shells); ReLU has homogeneous $f_+(s) = \frac{1}{2}|s|$ and linear $f_-(s) = \frac{1}{2}s$ (collapsing radii along lines and blind to higher odd moments).
> - **Core Law:** Zero-bias ReLU probes **unoriented lines** ($R_L = \sum_{v \in L}\|v\|t_v$) + global mean $M_1$; Sigmoid/$\tanh$ probes **antipodal differences** ($D_v = t_v - t_{-v}$); SiLU/GELU probes **antipodal sums** ($P_v = t_v + t_{-v}$) + $M_1$.
> - **5-Minute Check:** Check whether your residual discrepancy is symmetric ($t_v = t_{-v}$), antipodal ($t_v = -t_{-v}$), or one-sided before choosing an activation.

#### Opening Failure & Intuition

Imagine two datasets in $\mathbb{R}^d$ — Population A and Population B — encoded by signed masses $t_v = P_A(v) - P_B(v)$ at points $v \in V$ (equivalently $P_X(v) \cdot g(v)$ for a target residual $g$). A bias-free neuron with activation $\phi : \mathbb{R} \to \mathbb{R}$ and weight vector $w$ measures
$$\mathcal{O}_\phi(t)(w) := \sum_{v \in V} t_v\,\phi(w^\top v).$$
If $\mathcal{O}_\phi(t)(w) = 0$ for every $w \in \mathbb{R}^d$, then **every linear readout of a zero-bias hidden layer using $\phi$ has the same expectation under A and B**. The discrepancy lies in $K_\phi(V)$. The output distributions can still differ.

Test two concrete 1D discrepancies on $V = \{-2, -1, 0, +1, +2\}$ (and $\{1, 2, 3\}$):
1. **Symmetric Radial Ring:** $t = (+1, -2, +2, -2, +1)$ on $\{-2, -1, 0, 1, 2\}$ ($t_v = t_{-v}$).
   - **$\tanh(wx)$ and Sigmoid $\sigma(wx)$** return **exact zero** for every $w$. Antipodal pairs cancel the odd parts, and the ring has zero total mass, cancelling the sigmoid constant.
   - **SiLU** returns $2\tanh(1)-2\tanh(1/2)\approx 0.598954$ at $w=1$, detecting the ring.
2. **One-Line Radial Balance:** $t = (+1, -2, +1)$ on $\{+1, +2, +3\}$.
   - **ReLU $\max(wx, 0)$** gives $w(1 - 4 + 3) = 0$ for $w > 0$ and $0$ for $w \le 0$ — **exact `0`** for every $w \in \mathbb{R}$!
   - **Sigmoid, $\tanh$, and SiLU** all detect it immediately (e.g., $\operatorname{SiLU}(w) - 2\operatorname{SiLU}(2w) + \operatorname{SiLU}(3w) = \frac{1}{2}w^2 + O(w^4)$).

#### Exact Mathematics Built From Basics

Center the constant at the origin $c := \phi(0)$ and split $\phi$ uniquely into three pieces:
$$\phi(s) = c + f_+(s) + f_-(s), \qquad f_+(s) := \frac{\phi(s) + \phi(-s)}{2} - c, \qquad f_-(s) := \frac{\phi(s) - \phi(-s)}{2}.$$

<!-- FIG:fig04_activations -->

Inspect the major activations right away:
- **ReLU:** $0 + \frac{1}{2}|s| + \frac{1}{2}s$. Its odd part is purely linear ($\implies$ sees only global mean $M_1 = \sum_v t_v v$, blind to all higher odd terms like $X_1 X_2 X_3$). Its even part is positively homogeneous ($|rs| = r|s|$ for $r > 0$), collapsing every point along an unoriented line $L$ into one sum $R_L := \sum_{v \in L}\|v\|t_v$.
- **$\tanh$ / Sigmoid:** $f_+(s) \equiv 0$, while $f_-(s)$ is smooth and nonpolynomial ($\tanh(2s) \neq 2\tanh(s)$). The odd part ignores every antipodal sum $P_v = t_v + t_{-v}$. Every antipodal difference $D_v = t_v - t_{-v}$ at every distinct radius is separated! Sigmoid additionally has $c = \frac{1}{2} \neq 0$, measuring $M_0 = \sum_v t_v$.
- **SiLU / GELU / Softplus:** Odd part is purely linear ($\frac{1}{2}s \implies M_1 = 0$), while even part is smooth and nonpolynomial ($\implies$ separates every $P_v$ at every radius). Softplus has $c = \log 2 \neq 0$ (seeing origin mass $t_0$); SiLU and GELU have $c = 0$ (leaving $t_0$ invisible).

<!-- EXPLORE:cancellation -->

On a single line the line sum and the global first moment together recover the two ray sums. To see what depth buys us, we need several lines whose first moments cancel. Try three diameters of the same circle.

<!-- FIG:geometry -->

#### When This Works — and Where It Breaks
- **Strengths:** Explains the exact geometric blind spots of every standard zero-bias activation in three lines of high-school algebra.
- **Limitations & Failure Boundaries:** This chapter analyzes a *single zero-bias layer* over unrestricted weights $w \in \mathbb{R}^d$; Chapters 9–10 show what changes when you add biases, multiplicative gates, depth, or bounded weight distributions.

#### Practitioner Checklist & Next Bridge
- **Remember the three geometric quotients:** unoriented lines (ReLU even), oriented rays (deep bias-free ReLU), and radius-resolved antipodal pairs $\{v, -v\}$ (Sigmoid/$\tanh$ odd, SiLU/GELU even).
- *Next:* Can we classify **every** continuous activation $\phi \in C(\mathbb{R})$ — including $\mathrm{ReLU}^k$, ELU, HardSwish, $\sin$, compact bumps, and exotic curves — with one single structure theorem? Chapter 8 proves it.

#### Sources and contributions for Chapter 7

**What we contribute.** We put these restrictions in the same signed-mass test. The ring and the balanced ray let a reader check separately which antipodal sums, differences and radial moments a neuron can see.

##### Earlier and related work

- [Héctor J. Sussmann (1992), Uniqueness of the weights for minimal feedforward nets with a given input-output map](https://doi.org/10.1016/S0893-6080%2805%2980037-1). The main theorem identifies irreducible single-hidden-layer tanh networks up to sign changes and permutations. Reading the signed input points as neuron weights gives the antecedent for tanh contrasts. The logistic case follows by centering and rescaling.
- [Yedi Zhang, Andrew Saxe and Peter E. Latham (2025), When Are Bias-Free ReLU Networks Effectively Linear Networks?](https://arxiv.org/abs/2406.12615). Theorem 1 and Corollary 2 give the linear-plus-even restriction for a bias-free ReLU network with one hidden layer. Applied to a signed contrast, the odd part measures its first moment.
- [Jamie Simon (2025), A complete characterization of the expressivity of shallow, bias-free ReLU networks](https://jamiesimon.io/blog/the-expressivity-of-shallow-relu-nets/). This expository note gives the converse in uniform approximation on the sphere. It explains why an even angular signal can survive while radial information is lost.
- [Dan Hendrycks and Kevin Gimpel (2016), Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415). Section 2 gives the Gaussian CDF and sigmoid gates defining GELU and SiLU. Their parity decompositions here follow by reflection.
- [Elfwing, Uchibe & Doya (2017 preprint), Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning](https://arxiv.org/abs/1702.03118). Defines the sigmoid-weighted linear unit. The signed-mass examples here use that activation.

---

## Chapter 8 — A General Theory of What an Activation Can See
### *The Activation Structure Theorem (`ACT.MASTER` Part I), Four Radial Regimes, One-Sided Smooth Rigidity, and Log-Periodic Counterexamples*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-8)

> **TL;DR — Diagnostic Card**
> - **Symptom:** Ad-hoc activation proofs break down whenever a new activation appears ($\mathrm{ReLU}^k$, ELU, HardSwish, $\sin$, $e^{-1/s^2}$), or a tempting folklore rule ("infinite-dimensional span means full separation") turns out to be false.
> - **Hidden Cause:** Different lines can only interact via polynomials; along a single line, nonpolynomial curves fall into four distinct radial dilation regimes — including sneaky log-periodic curves with infinite span that still collapse selected radii!
> - **Core Law (`ACT.1` & `ACT.1g+`):** If both centered parity profiles admit complete integer-power expansions at $0^+$ (for instance, if the activation is smooth up to zero separately from both sides), each parity channel on $s \ge 0$ is **either** a global polynomial (retaining exact power moments) **or** automatically **DIP** (separating every distinct radius on every line).
> - **5-Minute Check:** Write $f_+(s)$ and $f_-(s)$ for $s \ge 0$. Is it a polynomial on $[0, \infty)$? If not (and smooth at $0^+$), that parity channel separates every radius automatically!

#### Opening Failure & Intuition

You might guess that once a centered parity curve $f(s)$ has an infinite-dimensional span of stretched copies $\{f(rs) : r > 0\}$, distinct radii can never collide. **Counterexample (`ACT.1d`):** Take the continuous, nonpolynomial function
$$f(s) = |s|^{1.3}\exp\bigl(\cos(2\pi\log_2 |s|)\bigr) \quad (s \neq 0), \qquad f(0) = 0.$$
Its dilations span an **infinite-dimensional** space, yet substituting $2s$ shifts $\log_2|s|$ by $+1$, leaving $\cos(2\pi\log_2|s|)$ unchanged:
$$f(2s) = 2^{1.3} f(s) \qquad \forall s \in \mathbb{R}!$$
Putting mass $+2^{1.3}$ at $r = 1$ and $-1$ at $r = 2$ gives **exact zero** (`1.60e-15` in FP64)! Even subtler (`ACT.1e`): adding a base-2 and base-3 log-periodic wave $f = f_2 + f_3$ ($p \neq q$) has no nontrivial positive rescaling symmetry $f(as) = cf(s)$ with $a>0$, $a\ne 1$, yet still obeys a 4-radius collision $(D_2 - 2^p I)(D_3 - 3^q I)f = 0$ (`1.52e-15`)! No finite smoothness $C^K(\mathbb{R})$ rules this out (`ACT.1l`).

#### Exact Mathematics Built From Basics

Let the nonzero points of $V \subset \mathbb{R}^d$ lie on $q$ distinct unoriented lines $L_1, \dots, L_q$ with unit representatives $u_1, \dots, u_q$. Define the 1D line profiles $h_{\ell,+}(s) = \sum_r p_{\ell r} f_+(rs)$ and $h_{\ell,-}(s) = \sum_r d_{\ell r} f_-(rs)$ where $p_{\ell r} = t_{r u_\ell} + t_{-r u_\ell}$ and $d_{\ell r} = t_{r u_\ell} - t_{-r u_\ell}$.

<!-- FIG:same_radius -->

> **Theorem 8.1 (Exact Activation Quotient Theorem — `ACT.1`, Finite-Set Zero-Bias Classification).**
> *For any finite set $V \subset \mathbb{R}^d$ and continuous activation $\phi \in C(\mathbb{R})$, $t \in K_\phi(V)$ **if and only if**:*
> 1. **Constant mode:** $\phi(0) M_0 = 0$ (and if all $p_{\ell r} = 0$, then $M_0 = t_0$ — `[FORMALIZED]` `origin_vanish_of_antipodal_sum`).
> 2. **Line-local radial quotient:** For every line $\ell$ and parity $\sigma \in \{+, -\}$, $h_{\ell,\sigma} \in \mathcal{P}_{\le q-2}$ (interpreted as $\{0\}$ if $q = 1$).
> 3. **Global angular polynomial compatibility:** Writing $h_{\ell,\sigma}(s) = \sum_{j=1}^{q-2} a_{\ell,\sigma,j} s^j$, every surviving degree $j$ obeys $\sum_{\ell=1}^q a_{\ell,\sigma,j} u_\ell^{\otimes j} = 0$.

*Whiteboard proof sketch of line decoupling (`ACT.1a`):* For each $j \neq i$, pick $a_j \perp u_j$ with $u_i^\top a_j = 1$. Applying the $q - 1$ finite-difference operators $\Delta_{s_j a_j} H(w) = H(w + s_j a_j) - H(w)$ annihilates every line $\ell \neq i$, leaving $\Delta_{s_1}\cdots\Delta_{s_{q-1}} h_i(x) = 0$ — forcing continuous $h_i$ to be a polynomial of degree $\le q - 2$. **Lines can talk to each other ONLY through ordinary polynomials.**

Call a centered parity channel $f$ **DIP (Dilation-Independent modulo Polynomials)** if $\sum_i a_i f(r_i s) \in \mathcal{P}$ ($0 < r_1 < \dots < r_m$) forces all $a_i = 0$. Every continuous parity channel falls into **Four Exact Regimes**:
1. **Polynomial** ($f(s) = \sum_{j \in J} c_j s^j$) $\implies$ imposes global tensor moments $M_j = 0$.
2. **Finite-Dimensional Nonpolynomial Dilation Module (`ACT.1c`):** $\dim\operatorname{span}\{f(r\cdot)\} < \infty \iff f(s) = \sum_\lambda s^\lambda P_\lambda(\log s)$ on $s > 0$ ($\operatorname{Re}\lambda > 0$). Match the ordinary polynomial terms of the correct parity globally. The remaining terms impose finitely many power and log-power moments per line.
3. **Infinite-Dimensional with Finite Dilation Relations (`ACT.1d/1e`):** Log-periodic obstructions like $|s|^p e^{\cos(2\pi\log_2|s|)}$.
4. **DIP:** Separates every finite set of distinct positive radii cleanly!

> **Theorem 8.2 (One-Sided Smooth-at-Zero Dichotomy — `ACT.1g+`, `ACT.1g++`, `ACT.ORDINARY`).**
> *Let $f : [0, \infty) \to \mathbb{R}$ be continuous and admit a complete integer-power expansion at $0^+$ (in particular, $C^\infty$ on some $[0, \delta)$). Then **EITHER** $f|_{[0,\infty)}$ is globally a polynomial on $[0, \infty)$ (where matching-parity powers give global $M_j = 0$ and opposite-parity kinks give line-local $R_L^{(j)} = 0$, retaining $\min(m, |J_{\mathrm{kink}}|)$ radial degrees of freedom per line), **OR** $f$ is automatically **DIP**!*
> *(Additional DIP certificates: every nonzero compactly supported continuous function and every nonconstant ordinary-periodic function like $\sin, \cos$ is DIP — `ACT.1h/1i`.)*

<!-- PROOF_START: Complete Proof of One-Sided Smooth Rigidity (ACT.1g+, Core Formalized in Lean 4.33) -->
Assume $\sum_{i=1}^m a_i f(r_i s) = P(s)$ on $s \ge 0$ with $0 < r_1 < \dots < r_m$, $a_m \neq 0$, and $P \in \mathcal{P}$.
1. Set $A_n := \sum_i a_i r_i^n$. Dividing by $r_m^n$ gives $A_n / r_m^n \to a_m \neq 0$, so $A_n \neq 0$ for all $n \ge N_1$ (`largest_dilation_eventually_nonzero` in Lean). Matching asymptotic coefficients at $0^+$ yields $c_n A_n = [s^n]P = 0$ for $n > \max(\deg P, N_1)$, so $c_n = 0$ for all large $n$.
2. Let $J(s)$ be the finite polynomial of nonzero $c_n$, and set $h := f - J$ on $[0, \infty)$. Then $h(s) = o(s^N)$ for all $N$, so $\sum a_i h(r_i s)$ is a polynomial that is $o(s^N)$ for all $N$, hence identically $0$.
3. Solving for $x = r_m s$ gives $h(x) = \sum_{i < m} b_i h(\rho_i x)$ with $0 < \rho_i = r_i / r_m < 1$. Choose $N$ with $\gamma_N = \sum_{i < m} |b_i| \rho_i^N < 1$ (`exists_contraction_degree` in Lean). On any $[0, R]$, flatness at $0^+$ plus continuity gives $C_R := \sup_{0 < x \le R} |h(x)| / x^N < \infty$, hence $|h(x)| \le C_R x^N$. Iterating gives $|h(x)| \le \gamma_N^k C_R x^N \to 0$ (`flat_dilation_contraction_zero` in Lean), forcing $h \equiv 0$ on $[0, \infty)$. Thus $f = J$ globally on $[0, \infty)$. $\square$
<!-- PROOF_END -->

#### Complete Practical Activation Atlas (`ACT.ORDINARY`, Zero-Bias)

| Activation | Even ($s \ge 0$) | Odd ($s \ge 0$) | Exact Zero-Bias Kernel | Favored Geometry | Exact Blind Spot |
|---|---|---|---|---|---|
| **Identity** | $0$ | $s$ | $M_1 = 0$ | Global linear trends | All nonlinearities |
| **ReLU / LeakyReLU** ($0\le\alpha<1$ for the negative slope) | $\propto s$ | $\propto s$ | All $R_L^{(1)} = 0, M_1 = 0$ | One-sided directional spread & hinges | Higher odd moments; within-line radii |
| **$\mathrm{ReLU}^k$ (integer $k \ge 1$)** | $\frac{1}{2}s^k$ | $\frac{1}{2}s^k$ | $M_k = 0$ + opp.-parity $R_L^{(k)} = 0$ | Degree-$k$ directional spread | Collapses within-line radii to 1 moment |
| **$\tanh$ / $\sin$** | $0$ | DIP | All $D_v = 0$ | Antipodal contrasts & outlier immunity | All even/radial shells at $b = 0$ |
| **Sigmoid / HardSigmoid** | $0$ (centered) | DIP | All $D_v = 0, M_0 = 0$ | Antipodal contrasts + global mean | Centered even shells at $b = 0$ |
| **SiLU / GELU / HardSwish** | DIP | $\frac{1}{2}s$ | All $P_v = 0, M_1 = 0$ | Smooth even shells + linear pass-through | Nonlinear odd channel; origin $t_0$ |
| **Softplus** | DIP | $\frac{1}{2}s$ | All $P_v = 0, M_1 = 0, t_0 = 0$ | Positive smooth hinges + origin $t_0$ | Nonlinear odd channel at $b = 0$ |
| **ELU / SELU** | DIP | DIP | Every nonzero $t_v = 0$ | Smooth-left / linear-right asymmetry | Origin $t_0$ ($\phi(0) = 0$) |
| **SwiGLU / GEGLU** | *(gated)* | *(gated)* | All $D_v = 0, M_2 = 0$ | Higher-order odd bindings | Symmetric $P$ without ungated branch |
| **Exponential / Softmax** | DIP | DIP | Every $t_v = 0$ (fixed keys) | Smooth averaging & tropical needles | Irreducible needle floor (Ch. 21) |

#### When This Works — and Where It Breaks
- **Strengths:** Replaces ad-hoc case tables with a single classification theorem under explicit regularity assumptions.
- **Limitations & Failure Boundaries (Explicit Regularity Guard):** Never claim this classifies "every function without hypotheses!" The exact hypotheses require: finite evaluation set $V$, unrestricted weights $w \in \mathbb{R}^d$, and one-sided smoothness at $0^+$ for the dichotomy (`ACT.1g+`). Periodic activations can create global collisions on restricted weight sets; compactly supported bumps erase points outside their support on bounded weights; non-analytic smooth bumps ($e^{-1/s^2}$) invalidate Taylor-series arguments (which is why our proof uses flat contraction instead of analyticity!); and rank-deficient weight supports require support-relative classifications.

#### Practitioner Checklist & Next Bridge
- **Classify any candidate activation in 10 seconds:** check $\phi(0)$, then check whether $f_+(s)$ and $f_-(s)$ are global polynomials on $s \ge 0$.
- *Next:* Real neural networks have **biases**, **multiplicative gates**, and **depth**. Chapter 9 shows exactly which blind spots those levers remove — and one astonishing blind spot that even 1,000 layers of bias-free ReLU can *never* repair.

#### Sources and contributions for Chapter 8

**What we contribute.** We organize the finite-set kernel by parity, radius and the tensor moments that can cancel across lines. Theorem 8.2 gives a useful further test. One nontrivial relation among positive dilates modulo polynomials forces a continuous profile with a full integer-power expansion at zero to be polynomial everywhere on the half-line.

##### Earlier and related work

- [Martin D. Buhmann and Allan Pinkus (1999), Identifying Linear Combinations of Ridge Functions](https://doi.org/10.1006/aama.1998.0623). The uniqueness argument for sums of ridge functions gives the polynomial ambiguity behind ACT.1a. Here the directions are input lines and the variable is the neuron weight.
- [Allan Pinkus (2013), Smoothness and uniqueness in ridge function representation](https://doi.org/10.1016/j.indag.2012.10.004). Proposition 3.1 gives the precise degree bound q − 2 for a vanishing sum in q pairwise nonparallel directions. Theorem 8.1 applies it separately to the two parities and writes the remaining polynomial cancellation as tensor equations.
- [P. M. Anselone and J. Korevaar (1964), Translation invariant subspaces of finite dimension](https://doi.org/10.1090/S0002-9939-1964-0169048-7). Their classification by exponential polynomials becomes the finite dilation-span classification in ACT.1c under s = exp(x). One finite relation between translates need not imply finite-dimensional span.
- [Didier Sornette (1998), Discrete scale invariance and complex dimensions](https://arxiv.org/abs/cond-mat/9707012). The review explains log-periodic modulation of power laws under discrete rescaling. ACT.1e and Exercise 3.1 turn that known symmetry into explicit invisible signed contrasts.
- [Luís Carvalho, João L. Costa, José Mourão and Gonçalo Oliveira (2024), The Positivity of the Neural Tangent Kernel](https://arxiv.org/abs/2404.12928). Theorems 2–5 use finite differences and obtain strict positivity without biases under a nonproportionality hypothesis. The same-line radial relations treated here fall outside that hypothesis.
- [Leyang Zhang, Yaoyu Zhang and Tao Luo (2023), Geometry and Local Recovery of Global Minima of Two-layer Neural Networks at Overparameterization](https://arxiv.org/abs/2309.00508). The analytic activation assumptions and associated neuron independence argument already exploit infinitely many nonzero Taylor coefficients of both parities. Theorem 8.2 treats a single half-line profile with a full asymptotic expansion and also handles flat remainders.

---

## Chapter 9 — What Biases and Gates Change
### *Affine Lifting, Gating Pullback, SwiGLU Parity Flip, and the Deep ReLU Ray Wall*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-9)

> **TL;DR — Diagnostic Card**
> - **Symptom:** Adding a learnable bias eliminates every continuous nonpolynomial activation's kernel, adding a SwiGLU gate suddenly unlocks odd 3-way interactions, yet stacking 100 bias-free ReLU layers STILL cannot detect the contrast $2F(v)-F(2v)$.
> - **Hidden Cause:** Variable bias lifts every point onto its own line $(v, 1) \in \mathbb{R}^{d+1}$; multiplicative gating pulls back masses via $g \odot t$ (flipping $P \leftrightarrow D$); and bias-free ReLU remains positively homogeneous at *every* depth.
> - **Core Law (`ACT.2a–2g`):** Variable bias kills $K_\phi$ for all continuous nonpolynomial $\phi$; linear gating swaps $P \leftrightarrow D, M_j \mapsto M_{j+1}$; arbitrary-depth bias-free ReLU is forever stuck at the oriented-ray quotient, while depth-2 bias-free SiLU/GELU separates every nonzero point.
> - **5-Minute Check:** Never assume deep bias-free ReLU networks can separate radial shells along the same ray; include explicit biases, normalization, or non-homogeneous activations (SiLU/GELU/SwiGLU).

#### Opening Failure & Intuition

If zero-bias ReLU collapses lines, Sigmoid misses even shells, and SiLU misses odd interactions, what happens when we switch on the three architectural levers of real deep learning: **biases**, **multiplicative gates (SwiGLU/GEGLU)**, and **depth**? Each obeys a crisp functorial law.

#### Exact Mathematics Built From Basics

1. **Variable Bias as Affine Lifting (`ACT.2a`):** Rewrite $w^\top v + b = \widetilde w^\top \widetilde v$ with $\widetilde w = (w, b)$ and $\widetilde v = (v, 1) \in \mathbb{R}^{d+1}$. Can two distinct points $(v_1, 1)$ and $(v_2, 1)$ lie on the same line through the origin in $\mathbb{R}^{d+1}$? No: $(v_2, 1) = \lambda(v_1, 1) \implies \lambda = 1 \implies v_2 = v_1$. Thus every distinct point gets its own private line, and Theorem 8.1 immediately forces $\bigcap_{b\in\mathbb R}K_{\phi(\cdot+b)}(V)=\{0\}$ for every continuous nonpolynomial $\phi$!
   - *Single Fixed Offset Trap (`ACT.2b`):* Fixing one constant $b$ replaces $\phi(s)$ by $\psi_b(s) = \phi(s+b)$, giving a trivial kernel on **every finite set, including sets containing the origin**, iff $\phi(b) \neq 0$ and both parity channels of $\psi_b$ are DIP. For necessity, a nontrivial dilate relation yielding a polynomial can be turned into a zero relation. Apply $\prod_{j=0}^{m}(D_2-2^j I)$ for a polynomial of degree at most $m$, where $D_2 h(s)=h(2s)$. The largest surviving dilation has a unique nonzero coefficient. Place the resulting masses on opposite rays with the chosen parity. A single prescribed set may require less. For $\sin(s + b) = \sin b\cos s + \cos b\sin s$, choosing $b = \pi/2$ kills the odd channel (rank drops `7 → 4` on $\{-3,\dots,3\}$), and $b = \pi$ kills the even channel (rank `3`).
2. **Multiplicative Gating as Parity-Flipping Pullback (`ACT.2c–2d`, `[FORMALIZED]` `silent_gate_iff`):**
   $$\sum_v t_v\bigl(g(v)\phi(w^\top v)\bigr) = \sum_v \bigl(g(v)t_v\bigr)\phi(w^\top v).$$
   For $g_u(v)=u^\top v$, the gated signal has $P_v(g_u\odot t)=(u^\top v)D_v(t)$ and $M_1(g_u\odot t)=M_2(t)u$. With **all** $u$ available, SwiGLU is silent precisely when $D_v=0$ for every nonzero pair and $M_2=0$. With **one** fixed $u$, only the displayed products have to vanish. Adjoin one gated family to the ungated SiLU probes with $g(v)\ne g(-v)$ on every nonzero pair. Then $P_v(t)=P_v(g\odot t)=0$ gives an invertible two-by-two system on each pair.
3. **The Deep Bias-Free ReLU Ray Wall (`ACT.2f–2g`, `[FORMALIZED]` `pos_homog_comp`, `pos_homog_ray_blind`):**
   Because $\operatorname{ReLU}(cx) = c\operatorname{ReLU}(x)$ for all $c \ge 0$, **every bias-free ReLU network of arbitrary width and arbitrary depth remains positively homogeneous**: $F(rv) = r F(v)$ ($r \ge 0$). Two hidden layers allow independent values on distinct unit directions. At every depth, any ray-balanced pair like $t_v = +2, t_{2v} = -1$ produces **exact `0.0`** (`0.0` across 5 random layers in FP64)! By contrast, **two hidden layers of bias-free SiLU or GELU** separate every nonzero point (`ACT.2g`). To see this, choose $w$ with distinct nonzero projections $p_v=w^\top v$ on the nonzero inputs. The first layer returns $(\phi(p_v),\phi(-p_v))$. The coordinate difference equals $p_v$, and the sum is strictly positive. These vectors are distinct, nonzero and never antipodes, so the second layer separates the masses by Chapter 7.

<!-- FIG:ray_wall -->

#### When This Works — and Where It Breaks
- **Strengths:** Gives exact architectural separation rules for biases, gates, and depth without hand-waving.
- **Limitations & Failure Boundaries:** Check homogeneity again after adding biases, normalization or other activations. The sphere of radius $\sqrt d$ describes the normalized vector before any learned affine map, at zero stabilizer and nonzero denominator. A residual sum need not lie on that sphere. A trivial kernel alone gives no sample guarantee.

#### Practitioner Checklist & Next Bridge
- **Use SwiGLU/GEGLU when you want odd/higher-order interaction visibility without sacrificing smooth gradients.**
- **Never expect bias-free ReLU depth to fix within-ray radial blindness.**
- *Next:* How large is the signal from one visible contrast? Chapter 10 compares squared correlations and derives the RMSNorm Jacobian used in Chapter 17.

#### Sources and contributions for Chapter 9

**What we contribute.** We use signed masses to compare a fixed shift with variable bias and a fixed gate with an entire family of linear gates. Pairing a first-layer feature with its reflected feature also gives a short separation proof for two bias-free SiLU or GELU layers.

##### Earlier and related work

- [Moshe Leshno, Vladimir Ya. Lin, Allan Pinkus and Shimon Schocken (1993), Multilayer feedforward networks with a nonpolynomial activation function can approximate any function](https://doi.org/10.1016/S0893-6080%2805%2980131-5). The main density theorem with variable thresholds implies separation on any finite set for continuous nonpolynomial activations. With only finitely many points, a dense linear subspace of the response vectors already spans the whole space.
- [Luís Carvalho, João L. Costa, José Mourão and Gonçalo Oliveira (2024), The Positivity of the Neural Tangent Kernel](https://arxiv.org/abs/2404.12928). The discussion after Theorem 2 explicitly appends a constant coordinate to make distinct inputs nonproportional. This is the lifting used in ACT.2a. A fixed offset gives a different family of probes.
- [Yann N. Dauphin, Angela Fan, Michael Auli and David Grangier (2017), Language Modeling with Gated Convolutional Networks](https://proceedings.mlr.press/v70/dauphin17a.html). Section 2 introduces the gated linear unit as a product of two branches. The multiplication of the signed masses by a fixed gate is the dual description of that operation.
- [Noam Shazeer (2020), GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202). The GLU variants include GEGLU and SwiGLU. The chapter analyzes their bias-free form with independently variable linear projections.
- [Stefan Bamberger, Reinhard Heckel and Felix Krahmer (2023), Approximating Positive Homogeneous Functions with Scale Invariant Neural Networks](https://arxiv.org/abs/2308.02836). Theorem 2.5 covers the approximation of continuous positively homogeneous functions with at least two hidden layers, including bias-free ReLU. On a finite set this gives separation between distinct oriented rays subject to the homogeneity constraint.

---

## Chapter 10 — Why a Tiny Direction Can Dominate a Network
### *Normalized Probe Gain, $199\times$ Outlier Dominance, Small-Bias Collapse, and RMSNorm Angular Sensitivity*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-10)

> **TL;DR — Diagnostic Card**
> - **Symptom:** In a symmetric mixture with 1% outliers, the ratio of squared correlations for a steep $\tanh$ probe and a ReLU probe approaches 199 in a joint limit. Small positive biases can lose rank on a weight grid. Small-RMS keys can amplify tangential errors.
> - **Hidden Cause:** Statistical SNR is governed by the **variance-normalized probe Gram** $C_\phi$ (not binary rank); unbounded ReLU lets 1% outliers hijack variance; tiny bias $b$ leaves a $\Theta(b)$ rarity bottleneck; and RMSNorm amplifies tangential perturbations by $1/r(k)$ while crushing radial changes!
> - **Core Law (`ACT.3a–3j` & RMSNorm Jacobian):** $\mathbb{E}_{\omega\sim\mu}\mathrm{SNR}_\omega^2 = \frac{n\theta^2}{\sigma^2}\langle g, C_\phi g\rangle$; in the seven-point continuum example, small-bias conditioning decays as $s_{\min} = \Theta(b^{3/2})$ raw and $\lambda_{\min}(C_b) = \Theta(b)$ normalized; $DN(k) = \frac{I}{r(k)} - \frac{kk^\top}{d r(k)^3}$.
> - **5-Minute Check:** Check input outlier tails before using unbounded activations, never rely on tiny near-zero biases for radial separation, and inspect *post-RMSNorm cosine error* rather than raw pre-norm MSE alone.

#### Opening Failure & Intuition

If both ReLU and sigmoid have trivial kernels with freely varying biases, why might a particular probe work much better on a given dataset?

Algebraic visibility asks whether some probe responds. Normalized gain measures how much of a particular contrast a chosen probe captures. A sample interpretation requires a noise model and a statistic.

#### Exact Mathematics Built From Basics

##### 1. Normalized Probe Gain $C_\phi$ & Three-Point Dominance (`ACT.3a`, `ACT.4a`)
Fix $n$ design points and use the empirical inner product $\langle u,v\rangle=n^{-1}\sum_i u_i v_i$. Center $g$ and scale it to unit variance. In $Y_i=\theta g_i+\varepsilon_i$, take conditionally independent mean-zero errors of variance $\sigma^2$. Center each nonconstant $h_\omega(X)=\phi(w^\top X+b)$ and divide by its standard deviation to get $a_\omega$. For a probe fixed independently of the errors, $\langle a_\omega,Y\rangle$ has variance $\sigma^2/n$ and squared signal-to-noise ratio $n\theta^2G_\omega(g)/\sigma^2$, where $G_\omega(g)=\langle g,a_\omega\rangle^2$. Averaging over probes gives $\mathbb E_\mu G_\omega(g)=\langle g,C_\phi g\rangle$ with $C_\phi=\mathbb E_\mu[a_\omega\otimes a_\omega]$. The following population correlations use the stated input laws instead of empirical averages.

On the simplest possible dataset $X \sim \operatorname{Unif}\{-1, 0, +1\}$, with odd slope $A = \frac{h(1) - h(-1)}{2}$ and even bend $B = \frac{h(1)+h(-1)}{2} - h(0)$, exact arithmetic (`[FORMALIZED]` `three_point_identities`) gives $\rho_{\mathrm{odd}}^2 = \frac{3A^2}{3A^2+B^2}$, $\rho_{\mathrm{even}}^2 = \frac{B^2}{3A^2+B^2}$, $\rho_{\mathrm{right}}^2 = \frac{(3A+B)^2}{4(3A^2+B^2)}$:

| Feature ($X \in \{-1, 0, +1\}$) | Odd ($X$) | Even ($X^2 - \frac{2}{3}$) | One-Sided ($\mathbf{1}_{X=1}$) |
|---|---:|---:|---:|
| **ReLU** ($A = B = 0.5$) | `0.7500` | `0.2500` | **`1.0000`** |
| **$\tanh$ / Sigmoid** ($B = 0$) | **`1.0000`** | `0.0000` | `0.7500` |
| **SiLU** | `0.9335` | `0.0665` | `0.9325` |
| **GELU** | `0.8655` | `0.1345` | `0.9782` |
| **SwiGLU ($X\operatorname{SiLU}(X)$)** | `0.3905` | `0.6095` | `0.8677` |
| **Square ($X^2$)** ($A = 0$) | `0.0000` | **`1.0000`** | `0.2500` |

Three different activations score $R^2 = 1.0000$ on three different geometries on the exact same 3 points!

##### 2. Sharp $199\times$ Outlier Dominance & Small-Bias Collapse (`ACT.4`, `ACT.3h–3j`)
- **Outliers:** For symmetric $X$ with $|X|=1$ with probability $1-\eta$ and $|X|=R$ with probability $\eta=0.01$, take $g(X)=\operatorname{sign}(X)$. Write $m_j=\mathbb E|X|^j$. Then $\rho_{\rm ReLU}^2=m_1^2/(2m_2-m_1^2)\to\eta/(2-\eta)$ as $R\to\infty$. For $\tanh(aX)$, $\rho^2=(\mathbb E\tanh(a|X|))^2/\mathbb E[\tanh^2(a|X|)]$. As both $R$ and $a$ tend to infinity, the ratio of these squared correlations approaches $(2-\eta)/\eta=199$. This compares two probes on a specified target.
- **Small-bias conditioning:** Give $V=\{-3,\dots,3\}$ and $w\in[-1,1]$ their uniform laws. Let $A_bt(w)=\sum_{x\in V}t_x(wx+b)_+$ and form $C_b$ from the features centered and standardized over $V$, ignoring $w=0$ of measure zero. As $b\downarrow0$, $s_{\min}(A_b)=\Theta(b^{3/2})$ and $\lambda_{\min}(C_b|_{\mathbf1^\perp})=\Theta(b)$.
   - **Lower bounds:** Substitute $w=bt$ on $|w|\le2b$. The seven profiles $(1+tx)_+$ are independent on $[-2,2]$ because the six nonconstant ones have distinct interior kinks and the seventh is constant. Their Gram matrix is positive definite. The raw squared gain therefore has a lower bound of order $b^3$ from amplitude $b$ and interval width $4b$. Standardization cancels the amplitude and the centered features span the contrast space, giving a lower bound of order $b$ there.
   - **Upper bounds:** For $|w|\ge b$ the feature lies in the span of $x_+,(-x)_+,\mathbf1_{x\ge0},\mathbf1_{x\le0}$. Choose a unit contrast orthogonal to these four vectors and the constant. Only $|w|<b$ contributes, with amplitude $O(b)$ raw and $O(1)$ standardized. This proves both rates. On a symmetric grid of step $\Delta$ containing zero and at least two positive weights, $0<b\le\Delta$ leaves exactly those four independent directions and the constant, hence raw rank five.

##### 3. RMS Normalization and Angular Sensitivity (Direct Bridge to Chapter 17!)
Qwen3 uses QK-Norm in addition to pre-normalization. For a head that normalizes its key $k$ by stabilized RMS, first omit the learned gain and write
$$N(k) := \frac{k}{r(k)}, \qquad r(k) := \sqrt{\|k\|_2^2 / d + \epsilon}.$$
Differentiate $N(k)$ directly using the product and chain rules:
$$DN(k) = \frac{I}{r(k)} - \frac{k k^\top}{d\,r(k)^3}.$$
Test its action on two orthogonal perturbation directions:
- **Tangential perturbation ($h \perp k$):** $DN(k)h = \mathbf{\frac{h}{r(k)}}$! A token whose pre-norm RMS $r(k)$ is $10\times$ smaller has its directional perturbations **amplified $10\times$**!
- **Radial perturbation (parallel to $k$):** $DN(k)k = \frac{\epsilon}{r(k)^3} k \to \mathbf{0}$ as $\epsilon \to 0$: radial scale changes vanish while angular changes survive!

<!-- FIG:fig05_outliers_rmsnorm -->

With a learned gain vector $\gamma$, the Jacobian becomes $\operatorname{diag}(\gamma)DN(k)$. Chapter 17 tests the downstream effect in a particular model. Its measured trace share and loss change require data beyond this local derivative.

#### When This Works — and Where It Breaks
- **Strengths:** Bridges algebraic rank cleanly to finite-sample SNR, outlier robustness, bias conditioning, and RMSNorm amplification.
- **Limitations & Failure Boundaries:** No single activation dominates globally (`ACT.MASTER` boundary): if the true target *is* proportional to magnitude $|X|$ rather than $\operatorname{sign}(X)$, odd $\tanh$ has zero correlation on a symmetric input law, while ReLU can respond. Likewise, RMSNorm amplification cuts both ways — it rescues tiny-RMS signals from vanishing, while also amplifying quantization noise on tiny-RMS keys.

#### Practitioner Checklist & Next Bridge
- **Pair activation choice to tail geometry** (bounded activations or normalization for outlier-contaminated sign contrasts; hinges for one-sided magnitude signals).
- **Inspect post-RMSNorm cosine error alongside raw MSE** whenever analyzing normalized layers.
- *Next:* Chapter 11 finishes Part III with the exact calculus identity showing *how* an activation's second derivative $\phi''$ acts as a threshold filter, linking Radon curvature, Hermite spectra, and Walsh finite differences.

#### Sources and contributions for Chapter 10

**What we contribute.** We compare the same probes on three-point targets and a symmetric outlier mixture, then contrast continuous weights with a finite grid in a seven-point ReLU example. These calculations distinguish a weak but visible contrast from a contrast lost by discretization.

##### Earlier and related work

- [Francis Bach (2017), On the Equivalence between Kernel Quadrature Rules and Random Feature Expansions](https://jmlr.org/papers/v18/15-178.html). Section 2, especially the integral-operator factorization on page 5, gives the operator construction for random features. The chapter applies it to centered, variance-normalized scalar probes.
- [Biao Zhang and Rico Sennrich (2019), Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467). The RMSNorm definition and its gradient analysis precede this exercise. The displayed Jacobian differentiates the stabilized map before the learned gain.
- [Alex Henry, Prudhvi Raj Dachapally, Shubham Pawar and Yuxuan Chen (2020), Query-Key Normalization for Transformers](https://arxiv.org/abs/2010.04245). The attention modification normalizes queries and keys by their Euclidean lengths with a learned logit scale. It provides context for angular sensitivity. Its scaling differs from the stabilized RMS map in Exercise 3.4.
- [Mostafa Dehghani et al. (2023), Scaling Vision Transformers to 22 Billion Parameters](https://arxiv.org/abs/2302.05442). The query-key normalization intervention uses LayerNorm for training stability. An RMS-only Jacobian applies to architectures that specifically use RMS normalization.
- [Qwen Team (2025), Qwen3 Technical Report](https://arxiv.org/abs/2505.09388). Section 2 describes Qwen3 pre-normalization and QK-Norm. The trace share and quantization effects in Chapter 17 belong to the book’s own experiment.

---

## Chapter 11 — Curvature, Frequencies, and Hidden Interactions
### *Radon Curvature Transfer, Hermite Spectra, and Walsh Finite Differences*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]`

[Sources and contributions](#sources-and-contributions-for-chapter-11)

> **TL;DR — Diagnostic Card**
> - **Symptom:** Zero-bias ReLU misses odd contrasts orthogonal to linear functions. On three-bit parity, one parent-gated probe has a quadratic raw coefficient in the input scale, while the specified $\tanh$ probe has a cubic coefficient.
> - **Hidden Cause:** Once a discrepancy annihilates constant and linear functions, its response is a signed integral of hinge responses against curvature. Gaussian and uniform binary inputs also admit orthogonal degree expansions.
> - **Core Law (`ACT.3d–3f`):** $\int \phi(z)\,d\nu_w(z) = \int H_w(s)\,\phi''(s)\,ds$; Gaussian modes scale by $c_k = \mathbb{E}[\phi^{(k)}(Z)]/\sqrt{k!}$; binary cube correlations follow iterated finite differences $\prod_{i\in S}\delta_{w_i}\phi$.
> - **5-Minute Check:** Inspect $\phi''(s)$ (even vs. odd, localized vs. global) to know immediately which thresholds and parity orders an activation sees.

#### Opening Failure & Intuition

Which threshold responses does a smooth activation combine? Which parity orders survive on Gaussian input or on a uniform cube? These questions use different representations of the same probe.

#### Exact Mathematics Built From Basics

1. **Activation curvature as a threshold filter** (`ACT.3d`): Let $\nu_w$ be a compactly supported signed measure on the projection $z=w^\top x$ with $\int d\nu_w=\int z\,d\nu_w=0$. Its hinge sweep $H_w(s)=\int(z-s)_+\,d\nu_w(z)$ has compact support and $H_w''=\nu_w$. The order-two Peano kernel formula gives, for continuous $\phi$ with locally finite signed second derivative,
   $$\int\phi(z)\,d\nu_w(z)=\int H_w(s)\,d\phi'(s).$$
   Here $d\phi'$ is the distributional second derivative, equal to $\phi''(s)\,ds$ for smooth activations.
   - **ReLU:** Curvature is a unit atom at zero, shifted to $-b$ by an offset $b$. A zero-bias ReLU is blind to an odd signed contrast with zero first moment because $\operatorname{ReLU}(z)=(z+|z|)/2$. A skewed distribution can also change $\mathbb E|Z|$, so skewness alone does not determine this response.
   - **Softplus:** $\phi'' = \sigma'(s) > 0$ (bell-shaped positive hinge average).
   - **Sigmoid / $\tanh$:** The second derivative is odd, with positive curvature on the negative half-line and negative curvature on the positive half-line.
   - **GELU:** $\phi''(s) = (2 - s^2)\varphi(s)$ (even Gaussian-weighted curvature, FP64-verified to `3.43e-9`).
   - **Exponential:** $\phi''(s) = e^s$ (exponentially focuses on the largest positive projections — foreshadowing Chapter 19!).
2. **Gaussian Hermite & Binary Walsh Spectra (`ACT.3e–3f`):**
   - For $X\sim\mathcal N(0,I_d)$, $\|w\|=1$, and square-integrable target and probe, put $Z=w^\top X$ and $h_k=\operatorname{He}_k/\sqrt{k!}$ using probabilists’ Hermite polynomials. Then $\mathbb E[g(X)\phi(Z)]=\sum_{k\ge0}c_k\mathbb E[g(X)h_k(Z)]$ with $c_k=\mathbb E[\phi(Z)h_k(Z)]$. Gaussian integration by parts gives $c_k=\mathbb E[\phi^{(k)}(Z)]/\sqrt{k!}$ when justified. For ReLU, $c_{2m+1}=0$ for $m\ge1$ and $|c_{2m}|\asymp m^{-5/4}$.
   - For sigmoid and $\tanh$, all positive even orders vanish. The constant coefficient is $1/2$ for sigmoid and zero for $\tanh$. Every odd order survives. Indeed, with $\widehat f(\xi)=\int e^{-i\xi x}f(x)\,dx$, substituting $u=\sigma(x)$ gives $\widehat{\sigma'}(\xi)=\int_0^1u^{-i\xi}(1-u)^{i\xi}\,du=|\Gamma(1+i\xi)|^2>0$. Hence $\mathbb E[\sigma^{(2m+1)}(Z)]=(-1)^m(2\pi)^{-1}\int \xi^{2m}\widehat{\sigma'}(\xi)e^{-\xi^2/2}\,d\xi\ne0$. The same argument applies to $\tanh x=2\sigma(2x)-1$.
   - On the **uniform** binary cube, $\mathbb E[\chi_S(X)\phi(b+w^\top X)]=\mathbb E_{X_{S^c}}[(\prod_{i\in S}\delta_{w_i})\phi(b+\sum_{j\notin S}w_jX_j)]$ with $\delta_a f(z)=(f(z+a)-f(z-a))/2$. For $g=X_1X_2X_3$ and $T=X_1+X_2+X_3$, the raw coefficients of $\operatorname{ReLU}(aT)$ and $\operatorname{SiLU}(aT)$ vanish. Direct averaging gives $\mathbb E[g\tanh(aT)]=(\tanh(3a)-3\tanh a)/4=-2a^3+O(a^5)$ and $\mathbb E[gX_1\operatorname{SiLU}(a(X_2+X_3))]=(a/2)\tanh(a)=a^2/2+O(a^4)$. The parent multiplier $X_1$ stays at unit scale.

#### Worked Example & Executable Python Lab

```python
import itertools, numpy as np
from scipy.special import expit

# 1. Exact three-point dominance on {-1, 0, 1}
x = np.array([-1.0, 0.0, 1.0])
for name, h in [("ReLU", np.maximum(x, 0)), ("tanh", np.tanh(x)), ("SiLU", x * expit(x))]:
    A, B = (h[2] - h[0]) / 2.0, (h[2] + h[0]) / 2.0 - h[1]
    den = 3 * A**2 + B**2
    print(f"{name:5s} | odd={3*A**2/den:.4f} | even={B**2/den:.4f} | right={(3*A+B)**2/(4*den):.4f}")

# 2. Eight-row binary cube: zero vs cubic vs quadratic signal on g = X1*X2*X3
X = np.array(list(itertools.product([-1.0, 1.0], repeat=3)))
g, S, a = X.prod(axis=1), X.sum(axis=1), 0.01
c_relu = float(np.mean(g * np.maximum(a * S, 0)))
c_tanh = float(np.mean(g * np.tanh(a * S)))
c_swig = float(np.mean(g * X[:, 0] * (a * (X[:, 1] + X[:, 2])) * expit(a * (X[:, 1] + X[:, 2]))))
print(f"X1*X2*X3 (a=0.01) | ReLU={c_relu:.1e} | tanh={c_tanh:.2e} (cubic) | SwiGLU={c_swig:.2e} (quadratic)")
assert abs(c_relu) < 1e-15 and abs(c_swig) > 10 * abs(c_tanh)
```
*Verified output:* `ReLU=-4.3e-19` (machine zero), `tanh=-2.00e-06` (cubic), `SwiGLU=5.00e-05` (quadratic — `25×` stronger already at `a = 0.01`!).

#### When This Works — and Where It Breaks
- **Strengths:** Connects curvature, Hermite frequencies, and Walsh finite differences through one unifying elementary lens.
- **Limitations & Failure Boundaries:** The hinge argument needs the stated support or suitable tail control. The Hermite argument uses a standard Gaussian projection. Whitening sets second moments but does not generally restore Gaussian orthogonality.

#### Practitioner Checklist & Next Bridge
- **Match $\phi''$ to your residual geometry** (localized kink vs. odd contrast vs. smooth even bell vs. multiplicative gate).
- *Next:* Part III mapped what a static bank of neurons can see. **Part IV** turns on gradient descent and shows what networks actually *learn* first — and how to prove your discovery is real.

#### Sources and contributions for Chapter 11

**What we contribute.** We use the hinge, Hermite and Walsh representations to ask which contrast a probe can detect. In the eight-row example, multiplying by a known parent variable changes the leading power of the raw parity coefficient from cubic for tanh to quadratic for the specified gated probe.

##### Earlier and related work

- [Giuseppe Peano (1913), Resto nelle formule di quadratura espresso con un integrale definito](https://dolecki.perso.math.cnrs.fr/dolecki_greco_pro_Peano_II.pdf). Peano’s order-two kernel formula is the hinge integral in ACT.3d after the signed functional annihilates constants and linear terms. The link points to the historical account by Dolecki and Greco, page 12 and reference 48, which identifies the original, pp. 562–569.
- [Amit Daniely, Roy Frostig and Yoram Singer (2016), Toward Deeper Understanding of Neural Networks: The Power of Initialization and a Dual View on Expressivity](https://arxiv.org/abs/1602.05897). The normalized Hermite discussion on page 15 gives the orthonormal convention for Gaussian activation expansions. Correlating with a target keeps the signed coefficients. A dual kernel uses their squares.
- [Surbhi Goel, Sushrut Karmalkar and Adam Klivans (2019), Time/Accuracy Tradeoffs for Learning a ReLU with respect to Gaussian Marginals](https://arxiv.org/abs/1911.01462). Claim 1 computes the univariate ReLU Hermite coefficients. The odd orders above one vanish.
- [Surbhi Goel, Aravind Gollakota, Zhihan Jin, Sushrut Karmalkar and Adam Klivans (2020), Superpolynomial Lower Bounds for Learning One-Layer Neural Networks using Gradient Descent](https://arxiv.org/abs/2006.12011). Lemma A.2 reproduces the ReLU expansion. Remark A.11 explicitly leaves nonvanishing of every odd sigmoid coefficient unproved there. The Fourier calculation in the chapter supplies a separate justification.
- [Mo Zhou and Rong Ge (2024), How does Gradient Descent Learn Features – A Local Analysis for Regularized Two-Layer Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2024/file/527d9d8f89aec80d634e366a97f49ba8-Paper-Conference.pdf). Lemma A.1 gives the explicit ReLU coefficients and Stirling estimate. The exponent −5/4 concerns the nonzero even subsequence under orthonormal normalization.
- [Ryan O’Donnell (2014, revised 2021), Analysis of Boolean Functions](https://arxiv.org/abs/2105.10386). Definition 2.16 and Proposition 2.19 give the discrete derivative and its Fourier action. Iterating and averaging on the uniform cube yields the Walsh finite-difference formula used here.

---

## Part III Practice Problems & Worked Solutions

The exercises use the methods and sources in [Chapter 7](https://localsymmetry.github.io/hidden-information-book/ch07.html#sources-and-contributions-for-chapter-7), [Chapter 8](https://localsymmetry.github.io/hidden-information-book/ch08.html#sources-and-contributions-for-chapter-8), [Chapter 9](https://localsymmetry.github.io/hidden-information-book/ch09.html#sources-and-contributions-for-chapter-9), [Chapter 10](https://localsymmetry.github.io/hidden-information-book/ch10.html#sources-and-contributions-for-chapter-10), [Chapter 11](https://localsymmetry.github.io/hidden-information-book/ch11.html#sources-and-contributions-for-chapter-11). The numerical examples and worked solutions are Gnomon teaching materials.
### *Activation Classification (`ACT.1g+`), Gating Pullback, Heavy-Tail Reversals, and RMSNorm Amplification*

These four problems exercise the full General Activation Structure Theorem (`ACT.MASTER`, Chapters 7–11) — from zero-bias exact kernels to statistical reversals and differential geometry.

<!-- PROBLEM_START: 3.1 | ★ Computation | Rapid Classification via `ACT.1g+` -->
Using the parity decomposition $\phi^\pm(s) = \frac{1}{2}(\phi(s) \pm \phi(-s))$ and One-Sided Smooth-at-Zero Dilation Rigidity (`ACT.1g+`, Theorem 8.2), classify the **exact zero-bias kernel** of four activations not listed in the headline 4-row summary:

1. $\phi_1(s) = \operatorname{ReLU}(s)^2 = \max(0, s)^2$,
2. $\phi_2(s) = \log(1 + e^s) - \log 2$ (centered Softplus),
3. $\phi_3(s) = \operatorname{ELU}(s) = \begin{cases} s, & s \ge 0 \\ e^s - 1, & s < 0 \end{cases}$,
4. $\phi_4(s) = |s|^{1.5}\exp\!\bigl(\sin(2\pi\log_3 |s|)\bigr)$ for $s\ne0$, with $\phi_4(0)=0$.

For each activation, state what survives in the even and odd channels, and for $\phi_1$ and $\phi_4$ write down an **explicit nonzero finite-support collision measure $c$** sitting in $\ker\mathcal{O}_\phi$.

<!-- SOLUTION_START: Show Worked Solution (Problem 3.1) -->
1. **$\phi_1(s) = \operatorname{ReLU}(s)^2$ (Degree-2 Homogeneous):**
   - Even part: $\phi_1^+(s) = \frac{1}{2}s^2$ (pure degree-2 polynomial — sees only the global second moment $\sum c_i v_i v_i^\top = 0$).
   - Odd part: $\phi_1^-(s) = \frac{1}{2} s|s|$ (non-polynomial, positively homogeneous of degree 2 — collapses along each unoriented line $L$ to the single signed quadratic moment $\sum_{v \in L} c_v \operatorname{sign}_L(v)\|v\|^2 = 0$).
   - *Explicit collision:* Take $c(+v) = +4,\; c(+2v) = -1$ (or symmetrized $c(\pm v) = +4,\; c(\pm 2v) = -1$). Because $\phi_1(2s) = 4\phi_1(s)$ for all $s \in \mathbb{R}$, $4\phi_1(w^\top v) - \phi_1(2 w^\top v) \equiv \mathbf{0}$ for every weight vector $w$!

2. **$\phi_2(s) = \log(1 + e^s) - \log 2$ (Centered Softplus — Exact SiLU / GELU Class):**
   - Odd part: $\phi_2^-(s) = \frac{1}{2}\bigl(\log(1+e^s) - \log(1+e^{-s})\bigr) = \frac{1}{2}\log(e^s) = \mathbf{\frac{1}{2}s}$ (purely linear — sees ONLY the global dipole $\sum c_i v_i = 0$!).
   - Even part: $\phi_2^+(s) = \log\cosh(s/2) = \frac{s^2}{8} - \frac{s^4}{192} + \dots$ (smooth at $0^+$ with infinitely many nonzero Taylor terms). By `ACT.1g+`, $\phi_2^+$ has **DIP** — resolving every antipodal sum $P_v = c(v) + c(-v)$ at every radius individually! On 6 points $\{\pm v, \pm 2v, \pm 3v\}$, its probe matrix has exact rank **$4$** (3 radial antipodal sums + 1 global dipole).

3. **$\phi_3(s) = \operatorname{ELU}(s)$ (Both Channels DIP!):**
   - For $s > 0$: $\phi_3^+(s) = \frac{1}{2}(s + e^{-s} - 1) = \frac{s^2}{4} - \frac{s^3}{12} + \frac{s^4}{48} - \dots$ and $\phi_3^-(s) = \frac{1}{2}(s - e^{-s} + 1) = s - \frac{s^2}{4} + \frac{s^3}{12} - \dots$.
   - **Both** $\phi_3^+$ and $\phi_3^-$ are smooth at $0^+$ with infinitely many distinct nonzero powers of $s$! By `ACT.1g+`, **both channels have DIP**, forcing $P_v = 0$ AND $D_v = 0$, hence **$c(v) = 0$ for EVERY nonzero $v \neq 0$** (full rank `6` on $\{\pm v, \pm 2v, \pm 3v\}$!). Because $\phi_3(0) = 0$, zero-bias ELU is blind *only* to the origin mass $c(0)$.

4. **$\phi_4(s) = |s|^{1.5}\exp(\sin(2\pi\log_3 |s|))$ (Log-Periodic DIP Counterexample):**
   - Purely even ($\phi_4^- = 0$), continuous, with infinite-dimensional dilation span — yet NOT smooth at $0^+$, so `ACT.1g+` does not apply.
   - Because $\log_3|3s| = \log_3|s| + 1$ shifts $\sin$ by a full $2\pi$ period, $\phi_4(3s) = 3^{1.5}\phi_4(s) = 3\sqrt{3}\,\phi_4(s)$ identically!
   - *Explicit 2-point collision:* $c(v) = 3\sqrt{3},\; c(3v) = -1$ gives $3\sqrt{3}\,\phi_4(w^\top v) - \phi_4(3 w^\top v) \equiv \mathbf{0}$ for every $w \in \mathbb{R}^d$.
   - *Full kernel:* The origin is free. On each line with unit representative $u$, group positive radii by $r\sim r'$ when $r/r'=3^j$ for some integer $j$. In each class $B$ require $\sum_{r\in B}r^{3/2}(c(ru)+c(-ru))=0$, taking missing masses as zero. Indeed, every line profile scales by $3^{3/2}$ under tripling, so the only possible polynomial profile is zero. In $\log_3 s$, the remaining translates have distinct phases modulo one. Every Fourier coefficient of $\exp(\sin(2\pi x))$ is nonzero, since a shift turns sine into cosine and the product $\exp(e^{2\pi i x}/2)\exp(e^{-2\pi i x}/2)$ has strictly positive coefficients. The first as many modes as there are classes give an invertible Vandermonde system.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 3.2 | ★★ Whiteboard Proof | SwiGLU Pullback & Deep Bias-Free ReLU Ray Wall -->
**(a)** *(Whiteboard proof, $\le 5$ lines)* Let $g_u(x) := u^\top x$ be a linear gate and $t : V \to \mathbb{R}$ any signal on a symmetric finite set $V$. Recall $P_v(h) := h(v) + h(-v)$ (antipodal sum) and $D_v(h) := h(v) - h(-v)$ (antipodal difference). Prove the **Gating Pullback Identities** (`ACT.2c–2d`):
$$P_v(g_u \odot t) = (u^\top v)\,D_v(t), \qquad D_v(g_u \odot t) = (u^\top v)\,P_v(t),$$
and explain in one sentence why multiplying SiLU by a linear gate (SwiGLU) lets it detect odd antipodal signals that bare SiLU misses.

**(b)** *(Whiteboard proof, $\le 6$ lines)* Let $F(x) = W_L \operatorname{ReLU}(W_{L-1}\cdots \operatorname{ReLU}(W_1 x)\cdots)$ be an arbitrary **depth-$L$ bias-free ReLU network** of any width. Prove by induction on $L$ that $F(\lambda x) = \lambda F(x)$ for all $\lambda \ge 0$, and deduce that the 2-point measure $c(v) = +2,\; c(2v) = -1$ is permanently invisible to $F$ at every depth $L$ (`ACT.2f`).

<!-- SOLUTION_START: Show Worked Solution (Problem 3.2) -->
**(a) Gating Pullback Proof:**  
Since $g_u(-v) = u^\top(-v) = -(u^\top v) = -g_u(v)$, direct substitution yields:
$$P_v(g_u \odot t) = (u^\top v)t(v) + (-u^\top v)t(-v) = (u^\top v)\bigl(t(v) - t(-v)\bigr) = (u^\top v)\,D_v(t),$$
$$D_v(g_u \odot t) = (u^\top v)t(v) - (-u^\top v)t(-v) = (u^\top v)\bigl(t(v) + t(-v)\bigr) = (u^\top v)\,P_v(t). \quad \square$$
*Consequence:* Bare SiLU's nonlinear DIP channel sees only antipodal sums $P_v$; multiplying by $g_u$ swaps $D_v \leftrightarrow P_v$ whenever $u^\top v \neq 0$, pulling radius-resolved antipodal differences cleanly into SiLU's visible even channel!

**(b) Deep Bias-Free ReLU Ray Wall Proof:**  
- *Base case ($L = 1$):* For any $\lambda \ge 0$, $\operatorname{ReLU}(\lambda s) = \max(0, \lambda s) = \lambda\max(0, s) = \lambda\operatorname{ReLU}(s)$ entrywise, so $F_1(\lambda x) = W_1(\lambda x) = \lambda F_1(x)$ (and $\operatorname{ReLU}(W_1 \lambda x) = \lambda \operatorname{ReLU}(W_1 x)$).
- *Inductive step:* If layer $L - 1$ satisfies $h_{L-1}(\lambda x) = \lambda h_{L-1}(x)$ for $\lambda \ge 0$, then
  $$F_L(\lambda x) = W_L \operatorname{ReLU}\bigl(h_{L-1}(\lambda x)\bigr) = W_L \operatorname{ReLU}\bigl(\lambda h_{L-1}(x)\bigr) = \lambda W_L \operatorname{ReLU}\bigl(h_{L-1}(x)\bigr) = \lambda F_L(x).$$
- *Collision:* Setting $\lambda = 2$ gives $F(2v) = 2 F(v)$, hence
  $$\sum_{x} c(x) F(x) = 2 F(v) - F(2v) = 2 F(v) - 2 F(v) = \mathbf{0}$$
  for *every* choice of weights, widths, and depth $L \ge 1$. $\square$
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 3.3 | ★★★ Debugging Clinic | When $\tanh$ Loses to ReLU & Fixed-Offset `sin(s + b)` Collapse -->
After reading Chapter 10's limiting `199×` squared-correlation ratio, an engineer decides to replace **every** ReLU in their model with $\tanh$. Show quantitatively why no single activation dominates universally:

**(a) One-Sided Threshold Target on $\{-1, 0, +1\}$:** Let $X$ be uniform on $\{-1, 0, +1\}$ and let the target be $g(X) = \mathbf{1}_{X = +1} - \frac{1}{3}$ (zero mean). Compute the exact squared correlations $\rho^2(\operatorname{ReLU}(X), g(X))$ and $\rho^2(\tanh(X), g(X))$. Which activation wins?

**(b) Heavy-Tail Reversal:** Now let $X$ take values $\pm 1$ with probability $0.495$ each ($99\%$ bulk) and $\pm 100$ with probability $0.005$ each ($1\%$ outliers). Compute $\rho^2(\tanh(X), g(X))$ and $\rho^2(\operatorname{ReLU}(X), g(X))$ for **two** different targets on the *exact same* heavy-tailed input $X$:
1. The sign target $g_{\mathrm{sign}}(X) = \operatorname{sign}(X)$,
2. The magnitude target $g_{\mathrm{mag}}(X) = |X| - \mathbb{E}[|X|]$.

**(c) Fixed-Offset Periodic Rank Collapse (`ACT.3g`):** On the 7-point cube $\{0, \pm e_1, \pm e_2, \pm e_3\} \subset \mathbb{R}^3$, $\sin(w^\top x + 0.3)$ has full probe rank `7`. Explain why shifting the fixed offset to $b = \pi/2$ ($\sin(w^\top x + \pi/2)$) collapses rank from **`7 → 4`**.

<!-- SOLUTION_START: Show Worked Solution (Problem 3.3) -->
**(a) One-Sided Target on $\{-1, 0, +1\}$:**  
The values across $(-1, 0, +1)$ are:
- $g(X) = (-\frac{1}{3}, -\frac{1}{3}, +\frac{2}{3})$,
- $\operatorname{ReLU}(X) = (0, 0, 1) = g(X) + \frac{1}{3}$ (an **exact affine transformation** of $g(X)$!), so **$\rho^2(\operatorname{ReLU}(X), g(X)) = \mathbf{1.000}$**!
- $\tanh(X) = (-t, 0, +t)$ with $t = \tanh(1) > 0$ (mean $0$, variance $\frac{2}{3}t^2$). Its covariance with $g$ is $\frac{1}{3}[(-t)(-\frac{1}{3}) + (+t)(\frac{2}{3})] = \frac{t}{3}$, and $\operatorname{Var}(g) = \frac{2}{9}$, so
  $$\rho^2(\tanh(X), g(X)) = \frac{(t/3)^2}{(2t^2/3)(2/9)} = \frac{1/9}{4/27} = \mathbf{\frac{3}{4} = 0.750}.$$
ReLU captures `100%` of variance while $\tanh$ caps out at `75%`!

**(b) Heavy-Tail Reversal:**  
1. *Sign target $g_{\mathrm{sign}}(X) = \operatorname{sign}(X)$ ($\operatorname{Var} = 1$):*
   - $\tanh(X)$ takes $\pm 0.7616$ (99%) and $\pm 1.0000$ (1%), giving **$\rho^2(\tanh, g_{\mathrm{sign}}) = \mathbf{0.9990}$**.
   - For ReLU the mean and covariance with the sign target are both $0.995$. Its variance is $49.5050$ to four decimals, giving $\rho^2\approx 0.0200$. The squared-correlation ratio is about $49.96$ at $R=100$ and tends to $198.81$ at slope one as $R\to\infty$. The limit 199 also requires saturation of the bulk.
2. *Magnitude target $g_{\mathrm{mag}}(X) = |X| - 1.99$ ($\operatorname{Var} = 97.0299$):*
   - Because $\tanh(X)$ is purely **odd** and $|X|$ is purely **even** under the symmetric distribution of $X$, $\mathbb{E}[\tanh(X)\cdot |X|] = 0$, so **$\rho^2(\tanh, g_{\mathrm{mag}}) = \mathbf{0.0000}$** (complete blindness!).
   - Meanwhile $\operatorname{ReLU}(X)$ carries the positive half of $|X|$ ($\operatorname{Cov} = 48.5150$), giving **$\rho^2(\operatorname{ReLU}, g_{\mathrm{mag}}) = \frac{48.5150^2}{49.5050 \times 97.0299} = \mathbf{0.4900}$**!  
   *Takeaway:* On this mixture, the sign target favors $\tanh$ and the magnitude target favors ReLU. The target matters even when the input law stays fixed.

**(c) Fixed-Offset Collapse at $b = \pi/2$:**  
By the trig identity $\sin(s + \pi/2) = \cos(s)$, the shifted activation becomes **purely even**, killing its odd channel identically! On $\{0, \pm e_1, \pm e_2, \pm e_3\}$, all three antipodal differences $D_{e_1}, D_{e_2}, D_{e_3}$ fall into the kernel, leaving only the 4 even combinations ($c(0)$ and $P_{e_1}, P_{e_2}, P_{e_3}$) — collapsing rank from **`7 → 4`**.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 3.4 | ★★★★ Systems Challenge | Exact RMSNorm Tangential Amplification & Radon Curvature Transfer -->
**(a) Exact RMSNorm Jacobian Calculation:** Let $N(k) := k / r(k)$ where $r(k) = \sqrt{\frac{1}{d}\|k\|_2^2 + \epsilon}$ is per-head RMSNorm in dimension $d = 4$ with $\epsilon = 10^{-6}$. Consider a low-norm attention-sink key vector $k = (0.1, 0, 0, 0)^\top$.
1. Compute $r(k)$ and write out the exact $4 \times 4$ Jacobian matrix $DN(k) = \frac{1}{r(k)}\!\left(I_4 - \frac{1}{d\, r(k)^2} k k^\top\right)$.
2. Evaluate the output norm $\|DN(k) h\|_2$ for a unit **tangential** perturbation $h_\perp = (0, 1, 0, 0)^\top$ and a unit **radial** perturbation $h_\parallel = (1, 0, 0, 0)^\top$. Compute the ratio $\|DN(k) h_\perp\|_2 / \|DN(k) h_\parallel\|_2$ and explain how this links Chapter 10 directly to Chapter 17's `0.0004%` attention-sink collapse.

**(b) Radon Curvature Transfer (`ACT.3d`):** Recall $\langle \phi(w^\top \cdot), g\rangle = \int_{-\infty}^\infty H_w(t)\,\phi''(t)\,dt$ for zero-mean, zero-first-moment targets $g$. Compute $\phi''(0)$ for both $\operatorname{SiLU}(t) = t/(1 + e^{-t})$ and $\operatorname{GELU}(t) = t\,\Phi(t)$ (where $\Phi$ is the standard normal CDF), and explain why smooth, integrable $\phi''(t)$ attenuates high-frequency oscillations relative to ReLU's point mass $\phi''(t) = \delta_0$.

<!-- SOLUTION_START: Show Worked Solution (Problem 3.4) -->
**(a) RMSNorm Jacobian at $k = (0.1, 0, 0, 0)^\top$:**  
1. First compute the RMS denominator:
   $$r(k) = \sqrt{\frac{0.1^2}{4} + 10^{-6}} = \sqrt{0.0025 + 0.000001} = \sqrt{0.002501} \approx \mathbf{0.050010}.$$
   Notice $\frac{k_1^2}{4 r(k)^2} = \frac{0.0025}{0.002501} \approx 0.999600$, so $1 - \frac{k_1^2}{4 r(k)^2} = \frac{\epsilon}{r(k)^2} = \frac{10^{-6}}{0.002501} \approx 0.00039984$. Thus $DN(k)$ is diagonal:
   $$DN(k) = \operatorname{diag}\!\left(\frac{\epsilon}{r(k)^3},\; \frac{1}{r(k)},\; \frac{1}{r(k)},\; \frac{1}{r(k)}\right) \approx \operatorname{diag}\bigl(\mathbf{0.007995},\; \mathbf{19.996},\; \mathbf{19.996},\; \mathbf{19.996}\bigr).$$
2. Evaluating both unit perturbations:
   - **Tangential $h_\perp = (0,1,0,0)^\top$:** $\|DN(k) h_\perp\|_2 = 1/r(k) \approx \mathbf{19.996\times}$ amplification!
   - **Radial $h_\parallel = (1,0,0,0)^\top$:** $\|DN(k) h_\parallel\|_2 = \epsilon / r(k)^3 \approx \mathbf{0.007995}$ (crushed near zero!).
   - **Ratio:** $(1/r)/(\epsilon/r^3)=r^2/\epsilon=0.002501/10^{-6}=\mathbf{2{,}501\times}$.  
   *Bridge to Ch. 17:* In this four-dimensional example, small tangential errors are amplified about 20-fold before any learned gain. Chapter 17 separately measures a `0.0004%` share of the input covariance trace for the first-token positions in its calibration sample.

**(b) Curvature at Zero & Smooth Filtering:**  
- For $\operatorname{SiLU}(t) = t\sigma(t)$: $\operatorname{SiLU}'(t) = \sigma(t) + t\sigma'(t)$ and $\operatorname{SiLU}''(t) = 2\sigma'(t) + t\sigma''(t)$. At $t = 0$, $\sigma'(0) = \frac{1}{4}$, so **$\operatorname{SiLU}''(0) = 2(\frac{1}{4}) = \mathbf{0.5000}$**.
- For $\operatorname{GELU}(t) = t\Phi(t)$: $\operatorname{GELU}'(t) = \Phi(t) + t\varphi(t)$ and $\operatorname{GELU}''(t) = 2\varphi(t) - t^2\varphi(t)$ where $\varphi(0) = \frac{1}{\sqrt{2\pi}}$. Thus **$\operatorname{GELU}''(0) = \frac{2}{\sqrt{2\pi}} = \sqrt{\frac{2}{\pi}} \approx \mathbf{0.7979}$**.
- *Why sharp oscillations are attenuated:* The curvature of ReLU is $\delta_0$, whose Fourier transform equals one. The SiLU and GELU second derivatives are smooth, integrable signed functions. Their Fourier transforms tend to zero at high frequency by the Riemann–Lebesgue lemma. Both curvatures integrate to one, the difference of their limiting slopes.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->
