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


---

## Part III Practice Problems & Worked Solutions
### *Activation Classification (`ACT.1g+`), Gating Pullback, Heavy-Tail Reversals, and RMSNorm Amplification*

These four problems exercise the full General Activation Structure Theorem (`ACT.MASTER`, Chapters 7–11) — from zero-bias exact kernels to statistical reversals and differential geometry.

<!-- PROBLEM_START: 3.1 | ★ Computation | Rapid Classification via `ACT.1g+` -->
Using the parity decomposition $\phi^\pm(s) = \frac{1}{2}(\phi(s) \pm \phi(-s))$ and One-Sided Smooth-at-Zero Dilation Rigidity (`ACT.1g+`, Theorem 8.2), classify the **exact zero-bias kernel** of four activations not listed in the headline 4-row summary:

1. $\phi_1(s) = \operatorname{ReLU}(s)^2 = \max(0, s)^2$,
2. $\phi_2(s) = \log(1 + e^s) - \log 2$ (centered Softplus),
3. $\phi_3(s) = \operatorname{ELU}(s) = \begin{cases} s, & s \ge 0 \\ e^s - 1, & s < 0 \end{cases}$,
4. $\phi_4(s) = |s|^{1.5}\exp\!\bigl(\sin(2\pi\log_3 |s|)\bigr)$ (continuous log-periodic).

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
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 3.2 | ★★ Whiteboard Proof | SwiGLU Pullback & Deep Bias-Free ReLU Ray Wall -->
**(a)** *(Whiteboard proof, $\le 5$ lines)* Let $g_u(x) := u^\top x$ be a linear gate and $t : V \to \mathbb{R}$ any signal on a symmetric finite set $V$. Recall $P_v(h) := h(v) + h(-v)$ (antipodal sum) and $D_v(h) := h(v) - h(-v)$ (antipodal difference). Prove the **Gating Pullback Identities** (`ACT.2b`):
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
After reading Chapter 10's `199×` outlier dominance result, an engineer decides to replace **every** ReLU in their model with $\tanh$. Show quantitatively why no single activation dominates universally:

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
   - $\operatorname{ReLU}(X)$ has $\mathbb{E}[\operatorname{ReLU}] = 0.995$, $\operatorname{Var}(\operatorname{ReLU}) = 49.5050$, and $\operatorname{Cov}(\operatorname{ReLU}, g_{\mathrm{sign}}) = 0.995$, giving **$\rho^2(\operatorname{ReLU}, g_{\mathrm{sign}}) = \frac{0.995^2}{49.5050} = \mathbf{0.0200}$** — $\tanh$ beats ReLU by **`50.0×`** at $R = 100$ (and $\to \frac{1 - 0.005}{0.005} = \mathbf{199\times}$ as $R \to \infty$!).
2. *Magnitude target $g_{\mathrm{mag}}(X) = |X| - 1.99$ ($\operatorname{Var} = 97.0299$):*
   - Because $\tanh(X)$ is purely **odd** and $|X|$ is purely **even** under the symmetric distribution of $X$, $\mathbb{E}[\tanh(X)\cdot |X|] = 0$, so **$\rho^2(\tanh, g_{\mathrm{mag}}) = \mathbf{0.0000}$** (complete blindness!).
   - Meanwhile $\operatorname{ReLU}(X)$ carries the positive half of $|X|$ ($\operatorname{Cov} = 48.5150$), giving **$\rho^2(\operatorname{ReLU}, g_{\mathrm{mag}}) = \frac{48.5150^2}{49.5050 \times 97.0299} = \mathbf{0.4900}$**!  
   *Takeaway:* Bounded odd activations dominate on heavy-tailed sign targets, but ReLU wins infinitely on magnitude/even heavy-tailed targets. Match activation geometry to target geometry!

**(c) Fixed-Offset Collapse at $b = \pi/2$:**  
By the trig identity $\sin(s + \pi/2) = \cos(s)$, the shifted activation becomes **purely even**, killing its odd channel identically! On $\{0, \pm e_1, \pm e_2, \pm e_3\}$, all three antipodal differences $D_{e_1}, D_{e_2}, D_{e_3}$ fall into the kernel, leaving only the 4 even combinations ($c(0)$ and $P_{e_1}, P_{e_2}, P_{e_3}$) — collapsing rank from **`7 → 4`**.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 3.4 | ★★★★ Systems Challenge | Exact RMSNorm Tangential Amplification & Radon Curvature Transfer -->
**(a) Exact RMSNorm Jacobian Calculation:** Let $N(k) := k / r(k)$ where $r(k) = \sqrt{\frac{1}{d}\|k\|_2^2 + \epsilon}$ is per-head RMSNorm in dimension $d = 4$ with $\epsilon = 10^{-6}$. Consider a low-norm attention-sink key vector $k = (0.1, 0, 0, 0)^\top$.
1. Compute $r(k)$ and write out the exact $4 \times 4$ Jacobian matrix $DN(k) = \frac{1}{r(k)}\!\left(I_4 - \frac{1}{d\, r(k)^2} k k^\top\right)$.
2. Evaluate the output norm $\|DN(k) h\|_2$ for a unit **tangential** perturbation $h_\perp = (0, 1, 0, 0)^\top$ and a unit **radial** perturbation $h_\parallel = (1, 0, 0, 0)^\top$. Compute the ratio $\|DN(k) h_\perp\|_2 / \|DN(k) h_\parallel\|_2$ and explain how this links Chapter 10 directly to Chapter 17's `0.0004%` attention-sink collapse.

**(b) Radon Curvature Transfer (`ACT.4a`):** Recall $\langle \phi(w^\top \cdot), g\rangle = \int_{-\infty}^\infty H_w(t)\,\phi''(t)\,dt$ for zero-mean, zero-first-moment targets $g$. Compute $\phi''(0)$ for both $\operatorname{SiLU}(t) = t/(1 + e^{-t})$ and $\operatorname{GELU}(t) = t\,\Phi(t)$ (where $\Phi$ is the standard normal CDF), and explain why smooth bell-shaped $\phi''(t)$ filters out high-frequency sharp discontinuities relative to ReLU's point mass $\phi''(t) = \delta_0$.

<!-- SOLUTION_START: Show Worked Solution (Problem 3.4) -->
**(a) RMSNorm Jacobian at $k = (0.1, 0, 0, 0)^\top$:**  
1. First compute the RMS denominator:
   $$r(k) = \sqrt{\frac{0.1^2}{4} + 10^{-6}} = \sqrt{0.0025 + 0.000001} = \sqrt{0.002501} \approx \mathbf{0.050010}.$$
   Notice $\frac{k_1^2}{4 r(k)^2} = \frac{0.0025}{0.002501} \approx 0.999600$, so $1 - \frac{k_1^2}{4 r(k)^2} = \frac{\epsilon}{r(k)^2} = \frac{10^{-6}}{0.002501} \approx 0.00039984$. Thus $DN(k)$ is diagonal:
   $$DN(k) = \operatorname{diag}\!\left(\frac{\epsilon}{r(k)^3},\; \frac{1}{r(k)},\; \frac{1}{r(k)},\; \frac{1}{r(k)}\right) \approx \operatorname{diag}\bigl(\mathbf{0.007995},\; \mathbf{19.996},\; \mathbf{19.996},\; \mathbf{19.996}\bigr).$$
2. Evaluating both unit perturbations:
   - **Tangential $h_\perp = (0,1,0,0)^\top$:** $\|DN(k) h_\perp\|_2 = 1/r(k) \approx \mathbf{19.996\times}$ amplification!
   - **Radial $h_\parallel = (1,0,0,0)^\top$:** $\|DN(k) h_\parallel\|_2 = \epsilon / r(k)^3 \approx \mathbf{0.007995}$ (crushed near zero!).
   - **Ratio:** $19.996 / 0.007995 = 0.002501 / 10^{-6} = \mathbf{2{,}501\times}$!  
   *Bridge to Ch. 17:* Because an attention-sink key $k_0$ has tiny pre-norm RMS $r(k_0)$, it contributes almost nothing (`0.0004%`) to the unweighted input covariance $H_0$, yet **every** small tangential quantization error in $k_0$ gets multiplied by $1/r(k_0) \approx 20\times$ as it passes through per-head `k_norm`!

**(b) Curvature at Zero & Smooth Filtering:**  
- For $\operatorname{SiLU}(t) = t\sigma(t)$: $\operatorname{SiLU}'(t) = \sigma(t) + t\sigma'(t)$ and $\operatorname{SiLU}''(t) = 2\sigma'(t) + t\sigma''(t)$. At $t = 0$, $\sigma'(0) = \frac{1}{4}$, so **$\operatorname{SiLU}''(0) = 2(\frac{1}{4}) = \mathbf{0.5000}$**.
- For $\operatorname{GELU}(t) = t\Phi(t)$: $\operatorname{GELU}'(t) = \Phi(t) + t\varphi(t)$ and $\operatorname{GELU}''(t) = 2\varphi(t) - t^2\varphi(t)$ where $\varphi(0) = \frac{1}{\sqrt{2\pi}}$. Thus **$\operatorname{GELU}''(0) = \frac{2}{\sqrt{2\pi}} = \sqrt{\frac{2}{\pi}} \approx \mathbf{0.7979}$**.
- *Why smooth activations attenuate sharp jumps:* ReLU's curvature $\phi''(t) = \delta_0$ samples $H_w(0)$ pointwise (retaining all spatial frequencies), whereas SiLU and GELU convolve $H_w(t)$ against a smooth, rapidly decaying bell kernel $\phi''(t)$ whose Fourier transform decays exponentially — strongly damping high-frequency oscillations while preserving smooth low-order curvature.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->
