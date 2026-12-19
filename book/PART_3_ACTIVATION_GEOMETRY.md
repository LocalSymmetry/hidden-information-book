# PART III — WHY NEURAL ACTIVATIONS SEE DIFFERENT SHAPES

This is the geometric centerpiece of the book. Every practitioner learns early to plug `ReLU`, `GELU`, `SiLU`, `Sigmoid`, `tanh`, or `SwiGLU` into a neural network — and hears folklore like *"ReLU avoids vanishing gradients"* or *"SwiGLU works better in LLMs."* Rarely is anyone shown the exact structural truth:

**Different activation functions literally observe different quotients of your data — and weight thresholds, outliers, and frequencies through completely different geometric filters.**

In Part III, we build the **General Activation Structure Theorem** from nothing more than dot products, even/odd decomposition, finite differences, integration by parts, and first-year calculus — always stating exact regularity hypotheses and counterexamples alongside every classification.

---

## Chapter 7 — ReLU, Sigmoid, and the Shapes They Can Detect
### *Parity Channels, Unoriented Lines, and Antipodal Pairs*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** A wide single-layer network with Sigmoid/$\tanh$ completely misses a symmetric ring pattern, while an equally wide bias-free ReLU network completely misses a radial shift along a ray.
> - **Hidden Cause:** Subtracting $\phi(0)$ splits every activation into a constant mode, an even channel $f_+$, and an odd channel $f_-$. Sigmoid/$\tanh$ have $f_+ \equiv 0$ (blind to even shells); ReLU has homogeneous $f_+(s) = \frac{1}{2}|s|$ and linear $f_-(s) = \frac{1}{2}s$ (collapsing radii along lines and blind to higher odd moments).
> - **Core Law:** Zero-bias ReLU probes **unoriented lines** ($R_L = \sum_{v \in L}\|v\|t_v$) + global mean $M_1$; Sigmoid/$\tanh$ probes **antipodal differences** ($D_v = t_v - t_{-v}$); SiLU/GELU probes **antipodal sums** ($P_v = t_v + t_{-v}$) + $M_1$.
> - **5-Minute Check:** Check whether your residual discrepancy is symmetric ($t_v = t_{-v}$), antipodal ($t_v = -t_{-v}$), or one-sided before choosing an activation.

#### Opening Failure & Intuition

Imagine two datasets in $\mathbb{R}^d$ — Population A and Population B — encoded by signed masses $t_v = P_A(v) - P_B(v)$ at points $v \in V$ (equivalently $P_X(v) \cdot g(v)$ for a target residual $g$). A bias-free neuron with activation $\phi : \mathbb{R} \to \mathbb{R}$ and weight vector $w$ measures
$$\mathcal{O}_\phi(t)(w) := \sum_{v \in V} t_v\,\phi(w^\top v).$$
If $\mathcal{O}_\phi(t)(w) = 0$ for every $w \in \mathbb{R}^d$, then **no single-layer network of arbitrary width using $\phi$ can distinguish A from B** — the discrepancy lies in the activation kernel $K_\phi(V)$.

Test two concrete 1D discrepancies on $V = \{-2, -1, 0, +1, +2\}$ (and $\{1, 2, 3\}$):
1. **Symmetric Radial Ring:** $t = (+1, -2, +2, -2, +1)$ on $\{-2, -1, 0, 1, 2\}$ ($t_v = t_{-v}$).
   - **$\tanh(wx)$ and Sigmoid $\sigma(wx)$** return **exact `0`** for every $w \in \mathbb{R}$ because antipodal pairs cancel identically!
   - **SiLU** returns $\approx 0.562 \neq 0$ at $w = 1$ — seeing the ring immediately.
2. **One-Line Radial Balance:** $t = (+1, -2, +1)$ on $\{+1, +2, +3\}$.
   - **ReLU $\max(wx, 0)$** gives $w(1 - 4 + 3) = 0$ for $w > 0$ and $0$ for $w \le 0$ — **exact `0`** for every $w \in \mathbb{R}$!
   - **Sigmoid, $\tanh$, and SiLU** all detect it immediately (e.g., $\operatorname{SiLU}(w) - 2\operatorname{SiLU}(2w) + \operatorname{SiLU}(3w) = \frac{1}{2}w^2 + O(w^4)$).

<!-- FIG:fig04_activations -->

#### Exact Mathematics Built From Basics

Center the constant at the origin $c := \phi(0)$ and split $\phi$ uniquely into three pieces:
$$\phi(s) = c + f_+(s) + f_-(s), \qquad f_+(s) := \frac{\phi(s) + \phi(-s)}{2} - c, \qquad f_-(s) := \frac{\phi(s) - \phi(-s)}{2}.$$
Inspect the major activations right away:
- **ReLU:** $0 + \frac{1}{2}|s| + \frac{1}{2}s$. Its odd part is purely linear ($\implies$ sees only global mean $M_1 = \sum_v t_v v$, blind to all higher odd terms like $X_1 X_2 X_3$). Its even part is positively homogeneous ($|rs| = r|s|$ for $r > 0$), collapsing every point along an unoriented line $L$ into one sum $R_L := \sum_{v \in L}\|v\|t_v$.
- **$\tanh$ / Sigmoid:** $f_+(s) \equiv 0$, while $f_-(s)$ is smooth and nonpolynomial ($\tanh(2s) \neq 2\tanh(s)$). Every antipodal sum $P_v = t_v + t_{-v}$ vanishes; every antipodal difference $D_v = t_v - t_{-v}$ at every distinct radius is separated! Sigmoid additionally has $c = \frac{1}{2} \neq 0$, measuring $M_0 = \sum_v t_v$.
- **SiLU / GELU / Softplus:** Odd part is purely linear ($\frac{1}{2}s \implies M_1 = 0$), while even part is smooth and nonpolynomial ($\implies$ separates every $P_v$ at every radius). Softplus has $c = \log 2 \neq 0$ (seeing origin mass $t_0$); SiLU and GELU have $c = 0$ (leaving $t_0$ invisible).

#### When This Works — and Where It Breaks
- **Strengths:** Explains the exact geometric blind spots of every standard zero-bias activation in three lines of high-school algebra.
- **Limitations & Failure Boundaries:** This chapter analyzes a *single zero-bias layer* over unrestricted weights $w \in \mathbb{R}^d$; Chapters 9–10 show what changes when you add biases, multiplicative gates, depth, or bounded weight distributions.

#### Practitioner Checklist & Next Bridge
- **Remember the three geometric quotients:** unoriented lines (ReLU even), oriented rays (deep bias-free ReLU), and radius-resolved antipodal pairs $\{v, -v\}$ (Sigmoid/$\tanh$ odd, SiLU/GELU even).
- *Next:* Can we classify **every** continuous activation $\phi \in C(\mathbb{R})$ — including $\mathrm{ReLU}^k$, ELU, HardSwish, $\sin$, compact bumps, and exotic curves — with one single structure theorem? Chapter 8 proves it.

---

## Chapter 8 — A General Theory of What an Activation Can See
### *The Activation Structure Theorem (`ACT.MASTER` Part I), Four Radial Regimes, One-Sided Smooth Rigidity, and Log-Periodic Counterexamples*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** Ad-hoc activation proofs break down whenever a new activation appears ($\mathrm{ReLU}^k$, ELU, HardSwish, $\sin$, $e^{-1/s^2}$), or a tempting folklore rule ("infinite-dimensional span means full separation") turns out to be false.
> - **Hidden Cause:** Different lines can only interact via polynomials; along a single line, nonpolynomial curves fall into four distinct radial dilation regimes — including sneaky log-periodic curves with infinite span that still collapse selected radii!
> - **Core Law (`ACT.1` & `ACT.1g+`):** For any continuous activation $C^\infty$ on $[0, \delta)$ (covering every ordinary activation in deep learning!), each parity channel on $s \ge 0$ is **either** a global polynomial (retaining exact power moments) **or** automatically **DIP** (separating every distinct radius on every line).
> - **5-Minute Check:** Write $f_+(s)$ and $f_-(s)$ for $s \ge 0$. Is it a polynomial on $[0, \infty)$? If not (and smooth at $0^+$), that parity channel separates every radius automatically!

#### Opening Failure & Intuition

You might guess that once a centered parity curve $f(s)$ has an infinite-dimensional span of stretched copies $\{f(rs) : r > 0\}$, distinct radii can never collide. **Counterexample (`ACT.1d`):** Take the continuous, nonpolynomial function
$$f(s) = |s|^{1.3}\exp\bigl(\cos(2\pi\log_2 |s|)\bigr) \quad (s \neq 0), \qquad f(0) = 0.$$
Its dilations span an **infinite-dimensional** space, yet substituting $2s$ shifts $\log_2|s|$ by $+1$, leaving $\cos(2\pi\log_2|s|)$ unchanged:
$$f(2s) = 2^{1.3} f(s) \qquad \forall s \in \mathbb{R}!$$
Putting mass $+2^{1.3}$ at $r = 1$ and $-1$ at $r = 2$ gives **exact zero** (`1.60e-15` in FP64)! Even subtler (`ACT.1e`): adding a base-2 and base-3 log-periodic wave $f = f_2 + f_3$ ($p \neq q$) has **zero** pairwise symmetries $f(as) = cf(s)$, yet still obeys a 4-radius collision $(D_2 - 2^p I)(D_3 - 3^q I)f = 0$ (`1.52e-15`)! No finite smoothness $C^K(\mathbb{R})$ rules this out (`ACT.1l`).

#### Exact Mathematics Built From Basics

Let the nonzero points of $V \subset \mathbb{R}^d$ lie on $q$ distinct unoriented lines $L_1, \dots, L_q$ with unit representatives $u_1, \dots, u_q$. Define the 1D line profiles $h_{\ell,+}(s) = \sum_r p_{\ell r} f_+(rs)$ and $h_{\ell,-}(s) = \sum_r d_{\ell r} f_-(rs)$ where $p_{\ell r} = t_{r u_\ell} + t_{-r u_\ell}$ and $d_{\ell r} = t_{r u_\ell} - t_{-r u_\ell}$.

> **Theorem 8.1 (Exact Activation Quotient Theorem — `ACT.1`, Finite-Set Zero-Bias Classification).**
> *For any finite set $V \subset \mathbb{R}^d$ and continuous activation $\phi \in C(\mathbb{R})$, $t \in K_\phi(V)$ **if and only if**:*
> 1. **Constant mode:** $\phi(0) M_0 = 0$ (and if all $p_{\ell r} = 0$, then $M_0 = t_0$ — `[FORMALIZED]` `origin_vanish_of_antipodal_sum`).
> 2. **Line-local radial quotient:** For every line $\ell$ and parity $\sigma \in \{+, -\}$, $h_{\ell,\sigma} \in \mathcal{P}_{\le q-2}$ (interpreted as $\{0\}$ if $q = 1$).
> 3. **Global angular polynomial compatibility:** Writing $h_{\ell,\sigma}(s) = \sum_{j=1}^{q-2} a_{\ell,\sigma,j} s^j$, every surviving degree $j$ obeys $\sum_{\ell=1}^q a_{\ell,\sigma,j} u_\ell^{\otimes j} = 0$.

*Whiteboard proof sketch of line decoupling (`ACT.1a`):* For each $j \neq i$, pick $a_j \perp u_j$ with $u_i^\top a_j = 1$. Applying the $q - 1$ finite-difference operators $\Delta_{s_j a_j} H(w) = H(w + s_j a_j) - H(w)$ annihilates every line $\ell \neq i$, leaving $\Delta_{s_1}\cdots\Delta_{s_{q-1}} h_i(x) = 0$ — forcing continuous $h_i$ to be a polynomial of degree $\le q - 2$. **Lines can talk to each other ONLY through ordinary polynomials.**

Call a centered parity channel $f$ **DIP (Dilation-Independent modulo Polynomials)** if $\sum_i a_i f(r_i s) \in \mathcal{P}$ ($0 < r_1 < \dots < r_m$) forces all $a_i = 0$. Every continuous parity channel falls into **Four Exact Regimes**:
1. **Polynomial** ($f(s) = \sum_{j \in J} c_j s^j$) $\implies$ imposes global tensor moments $M_j = 0$.
2. **Finite-Dimensional Nonpolynomial Dilation Module (`ACT.1c`):** $\dim\operatorname{span}\{f(r\cdot)\} < \infty \iff f(s) = \sum_\lambda s^\lambda P_\lambda(\log s)$ on $s > 0$ ($\operatorname{Re}\lambda > 0$). Retains finitely many radial power/log-power moments per line.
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
| **ReLU / LeakyReLU** | $\propto s$ | $\propto s$ | All $R_L^{(1)} = 0, M_1 = 0$ | One-sided directional spread & hinges | Higher odd moments; within-line radii |
| **$\mathrm{ReLU}^k$ ($k \ge 1$)** | $\frac{1}{2}s^k$ | $\frac{1}{2}s^k$ | $M_k = 0$ + opp.-parity $R_L^{(k)} = 0$ | Degree-$k$ directional spread | Collapses within-line radii to 1 moment |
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

---

## Chapter 9 — What Biases and Gates Change
### *Affine Lifting, Gating Pullback, SwiGLU Parity Flip, and the Deep ReLU Ray Wall*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** Adding a learnable bias eliminates every nonpolynomial activation's kernel, adding a SwiGLU gate suddenly unlocks odd 3-way interactions, yet stacking 100 bias-free ReLU layers STILL cannot distinguish $(2v, -1)$ from $(v, +2)$.
> - **Hidden Cause:** Variable bias lifts every point onto its own line $(v, 1) \in \mathbb{R}^{d+1}$; multiplicative gating pulls back masses via $g \odot t$ (flipping $P \leftrightarrow D$); and bias-free ReLU remains positively homogeneous at *every* depth.
> - **Core Law (`ACT.2a–2g`):** Variable bias kills $K_\phi$ for all nonpolynomial $\phi$; linear gating swaps $P \leftrightarrow D, M_j \mapsto M_{j+1}$; arbitrary-depth bias-free ReLU is forever stuck at the oriented-ray quotient, while depth-2 bias-free SiLU/GELU separates every nonzero point.
> - **5-Minute Check:** Never assume deep bias-free ReLU networks can separate radial shells along the same ray; include explicit biases, normalization, or non-homogeneous activations (SiLU/GELU/SwiGLU).

#### Opening Failure & Intuition

If zero-bias ReLU collapses lines, Sigmoid misses even shells, and SiLU misses odd interactions, what happens when we switch on the three architectural levers of real deep learning: **biases**, **multiplicative gates (SwiGLU/GEGLU)**, and **depth**? Each obeys a crisp functorial law.

#### Exact Mathematics Built From Basics

1. **Variable Bias as Affine Lifting (`ACT.2a`):** Rewrite $w^\top v + b = \widetilde w^\top \widetilde v$ with $\widetilde w = (w, b)$ and $\widetilde v = (v, 1) \in \mathbb{R}^{d+1}$. Can two distinct points $(v_1, 1)$ and $(v_2, 1)$ lie on the same line through the origin in $\mathbb{R}^{d+1}$? No: $(v_2, 1) = \lambda(v_1, 1) \implies \lambda = 1 \implies v_2 = v_1$. Thus every distinct point gets its own private line, and Theorem 8.1 immediately forces $K_{\phi(\cdot + b)}(V) = \{0\}$ for every continuous nonpolynomial $\phi$!
   - *Single Fixed Offset Trap (`ACT.2b`):* Fixing one constant $b$ replaces $\phi(s)$ by $\psi_b(s) = \phi(s+b)$, separating all points iff $\phi(b) \neq 0$ and both parity channels of $\psi_b$ are DIP. For $\sin(s + b) = \sin b\cos s + \cos b\sin s$, choosing $b = \pi/2$ kills the odd channel (rank drops `7 → 4` on $\{-3,\dots,3\}$), and $b = \pi$ kills the even channel (rank `3`).
2. **Multiplicative Gating as Parity-Flipping Pullback (`ACT.2c–2d`, `[FORMALIZED]` `silent_gate_iff`):**
   $$\sum_v t_v\bigl(g(v)\phi(w^\top v)\bigr) = \sum_v \bigl(g(v)t_v\bigr)\phi(w^\top v).$$
   When $g_u(v) = u^\top v$ is odd, $P_v(g_u \odot t) = (u^\top v)(t_v - t_{-v}) = (u^\top v)D_v(t)$ and $M_1(g_u \odot t) = M_2(t) u$: linear gating performs the exact swap **$P \leftrightarrow D,\; M_j \mapsto M_{j+1}$**, turning SiLU's $(P = 0, M_1 = 0)$ into SwiGLU's $(D = 0, M_2 = 0)$! Adjoining just ONE generic multiplier with $g(v) \neq g(-v)$ (`antipodal_complement_sum/diff`) resolves every nonzero point via a $2 \times 2$ invertible system.
3. **The Deep Bias-Free ReLU Ray Wall (`ACT.2f–2g`, `[FORMALIZED]` `pos_homog_comp`, `pos_homog_ray_blind`):**
   Because $\operatorname{ReLU}(cx) = c\operatorname{ReLU}(x)$ for all $c \ge 0$, **every bias-free ReLU network of arbitrary width and arbitrary depth remains positively homogeneous**: $F(rv) = r F(v)$ ($r \ge 0$). Depth 2 separates opposite rays $+\theta$ vs. $-\theta$, **yet even at depth 1,000**, any ray-balanced pair like $t_v = +2, t_{2v} = -1$ produces **exact `0.0`** (`0.0` across 5 random layers in FP64)! By contrast, **two hidden layers of bias-free SiLU or GELU** separate every nonzero point (`ACT.2g`).

#### When This Works — and Where It Breaks
- **Strengths:** Gives exact architectural separation rules for biases, gates, and depth without hand-waving.
- **Limitations & Failure Boundaries:** Homogeneity arguments stop working the instant you add nonzero biases, residual LayerNorm/RMSNorm (which projects onto a sphere of radius $\sqrt{d}$!), or non-homogeneous activations. Even more crucially: Chapter 9 proves *algebraic* zero kernel with variable bias — it does **NOT** prove statistical efficiency! That gap is Chapter 10.

#### Practitioner Checklist & Next Bridge
- **Use SwiGLU/GEGLU when you want odd/higher-order interaction visibility without sacrificing smooth gradients.**
- **Never expect bias-free ReLU depth to fix within-ray radial blindness.**
- *Next:* If variable bias gives *every* nonpolynomial activation zero kernel, why do ReLU, Sigmoid, GELU, and SwiGLU still differ by factors of **$199\times$** in real statistical sample efficiency? Chapter 10 closes the gap — and derives the exact **RMSNorm Jacobian** that unlocks Chapter 17's attention-sink rescue!

---

## Chapter 10 — Why a Tiny Direction Can Dominate a Network
### *Normalized Probe Gain, $199\times$ Outlier Dominance, Small-Bias Collapse, and RMSNorm Angular Sensitivity*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** Even with biases enabled (zero algebraic kernel!), ReLU needs $199\times$ more samples than $\tanh$ under 1% radial outliers, tiny biases suffer silent grid collapse, and tiny-RMS tokens suddenly control downstream attention after RMSNorm.
> - **Hidden Cause:** Statistical SNR is governed by the **variance-normalized probe Gram** $C_\phi$ (not binary rank); unbounded ReLU lets 1% outliers hijack variance; tiny bias $b$ leaves a $\Theta(b)$ rarity bottleneck; and RMSNorm amplifies tangential perturbations by $1/r(k)$ while crushing radial changes!
> - **Core Law (`ACT.3a–3j` & RMSNorm Jacobian):** $\mathrm{SNR}_\omega^2 = \frac{n\theta^2}{\sigma^2}\langle g, C_\phi g\rangle$; small-bias conditioning decays as $s_{\min} = \Theta(b^{3/2})$ raw and $\lambda_{\min}(C_b) = \Theta(b)$ normalized; $DN(k) = \frac{I}{r(k)} - \frac{kk^\top}{d r(k)^3}$.
> - **5-Minute Check:** Check input outlier tails before using unbounded activations, never rely on tiny near-zero biases for radial separation, and inspect *post-RMSNorm cosine error* rather than raw pre-norm MSE alone.

#### Opening Failure & Intuition

Every PyTorch layer has a learnable bias. So a sharp practitioner asks: *"If ReLU + bias and Sigmoid + bias both have zero kernel (Chapter 9), why do they still behave totally differently on real data?"*

Because **algebraic visibility ($\lambda > 0$) tells you whether an infinite sample suffices; normalized probe gain ($\lambda$ magnitude) tells you how many samples you actually need!**

<!-- FIG:fig05_outliers_rmsnorm -->

#### Exact Mathematics Built From Basics

##### 1. Normalized Probe Gain $C_\phi$ & Three-Point Dominance (`ACT.3a`, `ACT.4a`)
For unit-variance centered target $g(X)$ under $Y = \theta g(X) + \varepsilon$ ($\operatorname{Var}(\varepsilon) = \sigma^2$), standardize neuron $h_\omega(X) = \phi(w^\top X + b)$ into $a_\omega(X) := (h_\omega - \mathbb{E}h_\omega)/\sqrt{\operatorname{Var}(h_\omega)}$. Its squared Pearson correlation is $G_\omega(g) = \langle g, a_\omega\rangle^2$, giving $\mathrm{SNR}_\omega^2 = \frac{n\theta^2}{\sigma^2} G_\omega(g)$ and expected probe gain $\mathbb{E}_\mu[G_\omega(g)] = \langle g, C_\phi g\rangle$ with Gram operator $C_\phi = \mathbb{E}_\mu[a_\omega \otimes a_\omega]$.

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
- **Outliers:** Let symmetric $X$ have $|X| = 1$ with probability $1 - \eta = 0.99$ and extreme outlier $|X| = R \to \infty$ with probability $\eta = 0.01$, with antipodal target $g(X) = \operatorname{sign}(X)$. Unbounded ReLU's variance is hijacked by the 1% outliers: $\rho_{\mathrm{ReLU}}^2 \to \frac{\eta}{2-\eta} \approx 0.005025$, whereas saturating $\tanh(aX)$ reaches $\rho^2 \to 1.0000$ — an exact **$\frac{2-\eta}{\eta} = 199\times$** sample-efficiency advantage!
- **Small-Bias Conditioning:** On $V = \{-3, \dots, 3\}$, even though any $b > 0$ gives ReLU full algebraic rank 7, raw conditioning collapses as $s_{\min}(A_b) = \Theta(b^{3/2})$ (measured FP64 slope `1.4986`), and variance normalization removes amplitude cost but **never** threshold rarity cost: $\lambda_{\min}(C_b|_{\mathbf{1}^\perp}) = \Theta(b)$ (measured slope `0.9837`). On a finite neuron weight grid of step $\Delta$, every $0 < b \le \Delta$ suffers **exact rank collapse `7 → 5`**!

##### 3. RMS Normalization and Angular Sensitivity (Direct Bridge to Chapter 17!)
Modern Transformers (Qwen, Llama, Gemma) place **RMSNorm** directly on hidden states — and per-head **QK-Norm** directly on attention keys $k$:
$$N(k) := \frac{k}{r(k)}, \qquad r(k) := \sqrt{\|k\|_2^2 / d + \epsilon}.$$
Differentiate $N(k)$ directly using the product and chain rules:
$$DN(k) = \frac{I}{r(k)} - \frac{k k^\top}{d\,r(k)^3}.$$
Test its action on two orthogonal perturbation directions:
- **Tangential perturbation ($h \perp k$):** $DN(k)h = \mathbf{\frac{h}{r(k)}}$! A token whose pre-norm RMS $r(k)$ is $10\times$ smaller has its directional perturbations **amplified $10\times$**!
- **Radial perturbation (parallel to $k$):** $DN(k)k = \frac{\epsilon}{r(k)^3} k \to \mathbf{0}$ as $\epsilon \to 0$: radial scale changes vanish while angular changes survive!

Remember that formula — in **Chapter 17**, this exact $1/r(k)$ amplification turns a `0.0004%`-energy attention-sink token into a full-model quantization catastrophe!

#### When This Works — and Where It Breaks
- **Strengths:** Bridges algebraic rank cleanly to finite-sample SNR, outlier robustness, bias conditioning, and RMSNorm amplification.
- **Limitations & Failure Boundaries:** No single activation dominates globally (`ACT.MASTER` boundary): if the true target *is* proportional to magnitude $|X|$ rather than $\operatorname{sign}(X)$, $\tanh$ saturation destroys the signal and ReLU wins! Likewise, RMSNorm amplification cuts both ways — it rescues tiny-RMS signals from vanishing, while also amplifying quantization noise on tiny-RMS keys.

#### Practitioner Checklist & Next Bridge
- **Pair activation choice to tail geometry** (bounded activations or normalization for outlier-contaminated sign contrasts; hinges for one-sided magnitude signals).
- **Inspect post-RMSNorm cosine error alongside raw MSE** whenever analyzing normalized layers.
- *Next:* Chapter 11 finishes Part III with the exact calculus identity showing *how* an activation's second derivative $\phi''$ acts as a threshold filter, linking Radon curvature, Hermite spectra, and Walsh finite differences.

---

## Chapter 11 — Curvature, Frequencies, and Hidden Interactions
### *Radon Curvature Transfer, Hermite Spectra, and Walsh Finite Differences*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** Folklore claims "ReLU detects skewness," yet unbiased ReLU returns exact zero on symmetric odd third moments, while SwiGLU detects 3-way binary parity quadratically faster than $\tanh$.
> - **Hidden Cause:** Integrating by parts twice reveals that any neuron's nonlinear response is the average of ReLU threshold cuts weighted by its second derivative $\phi''$; on Gaussian/binary inputs, Hermite and Walsh expansions separate degrees cleanly.
> - **Core Law (`ACT.3d–3f`):** $\int \phi(z)\,d\nu_w(z) = \int H_w(s)\,\phi''(s)\,ds$; Gaussian modes scale by $c_k = \mathbb{E}[\phi^{(k)}(Z)]/\sqrt{k!}$; binary cube correlations follow iterated finite differences $\prod_{i\in S}\delta_{w_i}\phi$.
> - **5-Minute Check:** Inspect $\phi''(s)$ (even vs. odd, localized vs. global) to know immediately which thresholds and parity orders an activation sees.

#### Opening Failure & Intuition

Why does ReLU excel at sharp piecewise boundaries, GELU smooth them cleanly, Sigmoid isolate opposite signs, and SwiGLU beat $\tanh$ on 3-way binary interactions $X_1 X_2 X_3$? One elementary integration-by-parts identity answers all four questions at once.

#### Exact Mathematics Built From Basics

1. **Activation Curvature $\phi''$ as a Threshold Filter (`ACT.3d`):** Project a zero-mean, zero-linear discrepancy onto direction $w$ ($z = w^\top x$, signed measure $\nu_w$) and define the ReLU hinge sweep $H_w(s) := \int (z - s)_+\,d\nu_w(z)$ (so $H_w'' = \nu_w$). Integrating by parts twice yields:
   $$\int \phi(z)\,d\nu_w(z) = \int H_w(s)\,\phi''(s)\,ds.$$
   - **ReLU:** $\phi'' = \delta_0$ (unit spike at threshold $0$; shifted ReLU puts the spike at $-b$). *Precision fix:* Zero-bias ReLU is 100% blind to centered odd third moments; it detects **one-sided directional spread and threshold imbalance**, while *shifted* ReLU localizes asymmetric tails!
   - **Softplus:** $\phi'' = \sigma'(s) > 0$ (bell-shaped positive hinge average).
   - **Sigmoid / $\tanh$:** $\phi''$ is **odd** (subtracts negative-side hinges from positive-side hinges, isolating antipodes).
   - **GELU:** $\phi''(s) = (2 - s^2)\varphi(s)$ (even Gaussian-weighted curvature, FP64-verified to `3.43e-9`).
   - **Exponential:** $\phi''(s) = e^s$ (exponentially focuses on the largest positive projections — foreshadowing Chapter 19!).
2. **Gaussian Hermite & Binary Walsh Spectra (`ACT.3e–3f`):**
   - For $X \sim \mathcal{N}(0, I_d)$ and $\|w\| = 1$, $\mathbb{E}[g(X)\phi(w^\top X)] = \sum_{k=0}^\infty c_k \mathbb{E}[g(X)\operatorname{He}_k(w^\top X)]$ with $c_k = \mathbb{E}[\phi^{(k)}(Z)]/\sqrt{k!}$. ReLU has $c_{2m+1} = 0$ ($m \ge 1$) and slow algebraic even decay $|c_{2m}| \asymp m^{-5/4}$ (`< 6e-17` FP64 error); Sigmoid/$\tanh$ has every even $c_{2m} = 0$ and every odd $c_{2m+1} \neq 0$.
   - On binary cubes $X \in \{-1, +1\}^d$, $\mathbb{E}[\chi_S(X)\phi(b + w^\top X)] = \mathbb{E}_{X_{S^c}}[\prod_{i \in S}\delta_{w_i}\phi(b + \sum_{j \notin S} w_j X_j)]$ where $\delta_a f(z) = \frac{1}{2}(f(z+a)-f(z-a))$. On $g = X_1 X_2 X_3$ at $b = 0$: unbiased ReLU/SiLU give `0.0`, $\tanh(a(X_1+X_2+X_3)) = -2a^3 + O(a^5)$ (**cubic**, slope `2.998`), whereas parent-gated SwiGLU $X_1\operatorname{SiLU}(a(X_2+X_3)) = \frac{a}{2}\tanh(a) = +\frac{1}{2}a^2 + O(a^4)$ (**quadratic**, slope `2.000`)!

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
- **Limitations & Failure Boundaries:** Exact Radon integration requires compact support (or sufficient tail decay) and locally finite $\phi''$; Hermite orthogonality assumes isotropic Gaussian inputs (non-Gaussian or heavy-tailed inputs couple degrees, requiring empirical whitening as in Chapter 14).

#### Practitioner Checklist & Next Bridge
- **Match $\phi''$ to your residual geometry** (localized kink vs. odd contrast vs. smooth even bell vs. multiplicative gate).
- *Next:* Part III mapped what a static bank of neurons can see. **Part IV** turns on gradient descent and shows what networks actually *learn* first — and how to prove your discovery is real.
