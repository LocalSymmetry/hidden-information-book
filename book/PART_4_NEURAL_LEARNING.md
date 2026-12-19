# PART IV — HOW NEURAL NETWORKS LEARN HIDDEN INFORMATION

Part III asked what a fixed bank of neurons can *see*. Now we turn the optimizer on. Why does gradient descent learn some visible signals $1{,}000\times$ faster than others? Why does an overparameterized neural network starve weak signals even from isotropic initialization? Why do fast shortcuts hijack training? And once a model *does* converge, how do you prove statistically — without fooling yourself via data leakage, wrong denominators, or floating-point floors — that it discovered something real?

---

## Chapter 12 — What Neural Networks Learn First
### *Spectral Learning Speed, the SwiGLU Binding Leap, and Fidelity Debt*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[PREREGISTERED]` · `[EMPIRICAL]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** Two patterns are both 100% visible to your architecture, yet gradient descent masters one in 10 steps while the other stalls indefinitely.
> - **Hidden Cause:** Fixed-feature learning time scales inversely with probe Gram eigenvalue ($t_\epsilon = \log(1/\epsilon)/\lambda_j$), while higher-order interactions like $H_3(w_*^\top X)$ sit on flat cubic saddles unless an already-learned lower-order *parent* feature flips curvature negative.
> - **Core Law (SwiGLU Binding Leap):** With parent alignment $\alpha = u^\top w_* > 0$, the cubic saddle of $H_3$ flips into a quadratic downward ridge with exact curvature $-6 c_2 \alpha < 0$; across $k$-step chains, effective signal decays as $\alpha_{\mathrm{eff}} = \prod_{j=1}^{k-1}\alpha_j$.
> - **5-Minute Check:** Check whether target interactions have observable lower-order parents; use multiplicative gating (SwiGLU/GEGLU) when a hierarchical staircase exists, and verify parent fidelity before stacking depth.

#### Opening Failure & Intuition

Train a wide fixed-feature neural network by gradient descent on squared loss $\mathcal{L} = \frac{1}{2}\mathbb{E}[(f(X) - g(X))^2]$. Suppose the true target $g$ contains two completely observable components: Component 1 has normalized probe eigenvalue $\lambda_1 = 10$, and Component 2 has eigenvalue $\lambda_2 = 0.01$. Both lie outside the kernel! Yet after 1,000 steps, Component 1 sits at 99.99% accuracy while Component 2 has barely moved.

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
where for SiLU, $c_2 \approx 0.350845$ and $D_\sigma \approx -0.185206$.

Evaluate the negative-correlation loss $\mathcal{J}(v) = -\mathcal{C}(u, v)$ moving away from an orthogonal start ($z = 0$) along $v(t) = v_0 \cos t + w_* \sin t$:
- **Without a parent ($\alpha = 0$):** $\mathcal{J}(v(t)) = -D_\sigma h t^3 + O(t^4)$ — both first and second derivatives vanish at $t = 0$, trapping gradient descent on a flat **cubic saddle** with polynomial escape time $\Theta(z_0^{-1})$.
- **With ANY imperfect parent ($\alpha > 0$):** the second derivative immediately turns strictly negative:
  $$\left.\frac{d^2}{dt^2}\mathcal{J}(v(t))\right|_{t=0} = -6 c_2 \alpha < 0!$$
  Escape time drops from polynomial $\Theta(z_0^{-1})$ to logarithmic $T(z_0 \to z_1) = \frac{1}{6 c_2 \alpha}\log(z_1/z_0) + O(1)$. At $\alpha = 0.7$, $-6 c_2(0.7) = -1.473551$ and $T(10^{-3}\to 0.1) = 3.125$; our preregistered $d = 64$ experiment (`PARITY-DYN-02`) measured curvature **`-1.473551`** (error `7.5e-9`) and **`128/128`** escapes at median time **`3.16`** vs. **`0/128`** at $\alpha = 0$.

#### When This Works — and Where It Breaks
- **Strengths:** Explains concretely why multiplicative gating (SwiGLU/GEGLU) accelerates hierarchical compositional learning without invoking mystique.
- **Limitations & Failure Boundaries (Fidelity Debt):** Chaining $k - 1$ imperfect parents with alignments $\alpha_1, \dots, \alpha_{k-1} \in (0, 1)$ yields effective signal $\alpha_{\mathrm{eff}} = \prod_{j=1}^{k-1}\alpha_j$ and sample complexity scaling as $\alpha_{\mathrm{eff}}^{-2}$. If each rung aligns at $0.5$, a 10-step chain loses $4^9 = 262{,}144\times$ in signal power! For unstructured $k$-way parity with no intermediate lower-order signals, the exponential Correlational Statistical Query (CSQ) wall remains unbroken.

#### Practitioner Checklist & Next Bridge
- **Separate *representability* (Part III) from *learning speed* (Part IV).** An activation can represent a function and still take infeasible steps to learn it.
- **Verify whether intermediate parent signals exist before adding multiplicative depth.**
- *Next:* Even when two signals are both learnable, they **compete** during gradient descent — and a fast shortcut can silently starve the true mechanism.

---

## Chapter 13 — When Learning One Pattern Prevents Learning Another
### *Riccati Mode Starvation, Coverage vs. Weight Decay, Environment Agreement, and the `ShiftDepth` Shortcut Catch*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[PREREGISTERED]` · `[EMPIRICAL]` · `[COUNTEREXAMPLE]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** A wide neural network fits the training set cleanly — even achieving 100% validation accuracy — yet collapses to 0% under a slight change in task depth or deployment environment.
> - **Hidden Cause:** Feature learning obeys logistic Riccati competition that polynomially starves weaker modes; ordinary weight decay kills weak signals outright; and fast shortcuts hijack training whenever benchmark splits share a subtle positional or environmental correlation.
> - **Core Law (Riccati Starvation & Environment Agreement):** When strong mode $\alpha_1$ reaches half-saturation, weak mode $\alpha_2$ is starved to $c_0^{1-\alpha_2/\alpha_1}$; penalizing inter-environment residual-gradient variance against unit-normalized shortcuts lifts acquisition rate to $C_{\mathrm{env}} = 1 - \bar\rho^2 + \lambda\operatorname{Var}_\omega(\rho_e)$.
> - **5-Minute Check:** Always include an equal-parameter baseline AND a depth/environment-shifted control (`ShiftDepth`) before celebrating 100% benchmark accuracy.

#### Opening Failure & Intuition

Suppose you train a 256-neuron network from perfectly isotropic random weights on a task with two genuine signals: strong $\alpha_1 = 1.0$ and weaker $\alpha_2 = 0.2$. Surely 256 neurons keep ample capacity on $\alpha_2$? **Wrong:** by the time $\alpha_1$ is half-learned, gradient flow has starved $\alpha_2$ toward zero.

Even more vividly, consider a real bug we caught in our own Stage 2 looped-Transformer benchmark (`Qwen/Qwen3-4B` register-tracking pilot, 2026):
- In **v1** of our synthetic multi-hop register-tracking generator, both a looped model (`G3`) and an equal-parameter nonrecurrent control (`B3`) shot straight to **`100.0%` accuracy** on in-distribution validation (`confirm_id`) AND **`100.0%` accuracy** on a reformatted prompt (`shifted_format`)!
- Yet on the preregistered **`shifted_depth`** split (changing hop count from $5 \to 7$), **BOTH models collapsed to `0.0%`!!**
- Why? One subtle line in the data generator (`chain_vars = [vars_used[i % n_vars] ...]`) caused the target variable to inherit the *first printed digit* whenever `hops < n_vars`, and always overwrite it when `hops == n_vars`. Both networks ignored the 5-step register updates completely and memorized the 1-hop positional shortcut! Without our equal-parameter `B3` control and `ShiftDepth` anti-shortcut gate, a naive evaluation would have reported a spurious `100%` breakthrough.

#### Exact Mathematics Built From Basics

##### 1. The Learned-Cut Riccati Equation & Mode Starvation
Fitting a centered quadratic teacher $Y = (X^\top D X - \operatorname{tr} D)/\sqrt{2}$ ($X \sim \mathcal{N}(0, I_d)$, eigenvalues $\alpha_1 > \alpha_2 > \dots > 0$) with learned feature Gram $C(t) = W(t)^\top W(t)$ under MSE gradient flow yields the exact matrix Riccati ODE (scalar logistic growth on each eigenmode from $C(0) = c_0 I$):
$$\dot C = D C + C D - 2 C^2 \quad \Longleftrightarrow \quad \dot c_j = 2\alpha_j c_j - 2 c_j^2, \qquad c_j(t) = \frac{\alpha_j c_0}{c_0 + (\alpha_j - c_0)e^{-2\alpha_j t}}.$$
At time $T_1 = \frac{1}{2\alpha_1}\log((\alpha_1 - c_0)/c_0)$ when dominant mode $\alpha_1$ reaches half-saturation ($c_1(T_1) = \alpha_1/2$), weaker mode $\alpha_2$ sits at:
$$c_2(T_1) \;\approx\; c_0^{\,1 - \alpha_2/\alpha_1} \;\xrightarrow{c_0 \downarrow 0}\; 0!$$
Now compare two regularizers:
- **Ordinary weight decay** $\frac{\lambda}{2}\|W\|_F^2$ shifts every growth rate to $\alpha_j - \lambda$ — **permanently killing** every genuine mode with $\alpha_j \le \lambda$.
- **Coverage regularization** $\frac{\gamma}{4}\|C - \tau I\|_F^2$ produces steady state $C_\infty = \frac{D + \gamma\tau I}{1 + \gamma}$, guaranteeing a strict measurement floor $\lambda_{\min}(C_\infty) \ge \frac{\gamma\tau}{1 + \gamma} > 0$ in every direction!

##### 2. Shortcut Starvation & Unit-Normalized Environment Agreement
Suppose a fast linear shortcut $S$ correlates with true invariant feature $G$ at level $\rho_e$ inside environment $e \in \mathcal{E}$. In one environment, the shortcut starves the invariant feature by $(1 - \rho^2)$: as $|\rho| \to 1$, capture time explodes as $\Theta\bigl(\frac{1}{\epsilon(1-\rho^2)}\bigr)$.

When training spans multiple environments with *same-sign* varying correlations — e.g., $\rho_1 = +0.995$ and $\rho_2 = +0.85$ (so environment reweighting cannot cancel them!) — normalize the shortcut per environment via $P_i := S_i / \widehat{\mathbb{E}}_{e(i)}[S^2]$ so $\frac{1}{n_e}\sum_{i \in e} P_i S_i = 1$ identically in every environment, and penalize inter-environment variance of $g_e := \frac{1}{n_e}\sum_{i \in e} P_i r_{\theta, i}$:
$$\mathcal{J}(\theta) = \frac{1}{2}\sum_e \omega_e \mathbb{E}_e[r_\theta^2] + \frac{\lambda}{2}\operatorname{Var}_\omega(g_e) \quad \Longrightarrow \quad C_{\mathrm{env}} = 1 - \bar\rho^2 + \lambda\operatorname{Var}_\omega(\rho_e).$$
In our preregistered benchmark `SHORTCUT-CAP-03B` ($\rho = +0.995, +0.85$), both pooled ERM and balanced ERM stalled at shifted MSE **`3.7704`**, while unit-normalized environment agreement slashed shifted MSE **`28,498×`** to **`0.000132`** (`cos = 0.99999`).

#### When This Works — and Where It Breaks
- **Strengths:** Explains both *why* weak features vanish under gradient descent and *how* multi-environment gradient variance breaks same-sign shortcuts without discarding data.
- **Limitations & Failure Boundaries:** (1) **Observational identifiability ceiling:** If a shortcut's correlation $\rho_e$ is *identical* across every training environment ($\operatorname{Var}_\omega(\rho_e) = 0$) and only shifts at deployment, **no purely observational method can detect it.** (2) Overshooting the coupled-Hessian step-size ceiling destabilizes environment-variance penalties.

#### Practitioner Checklist & Next Bridge
- **Never trust an in-distribution 100% score without a symmetry/depth-shifted control (`ShiftDepth`) and an equal-parameter baseline.**
- **Use coverage regularization instead of heavy weight decay when weak secondary features matter.**
- *Next:* Once a model passes your first sanity checks, how do you run an airtight statistical and numerical audit so you never ship a false discovery? Chapter 14 is our Experimental Hygiene Checkpoint.

---

## Chapter 14 — How to Know Whether a Hidden Signal Is Real
### *Empirical Whitening, Dense-Signal Floors, the Four-Certificate Gate, Denominator Traps, and BF16 Precision Audits*

> **Badges:** `[PROVED]` · `[PREREGISTERED]` · `[EMPIRICAL]` · `[COUNTEREXAMPLE]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** A freshly discovered feature or causal-intervention metric shows an exciting effect ($p < 10^{-6}$ or a large interaction term), yet fails to replicate in deployment or vanishes under higher precision.
> - **Hidden Cause:** Four silent traps ruin real ML studies: (1) post-selection / row-splitting leakage, (2) forced low-rank distillation destroying dense signals, (3) miscounted effective sample denominators, and (4) low-precision floating-point (`BF16`) ULP floors faking causal interactions.
> - **Core Law (Four-Certificate Gate):** Do ALL adaptive search, whitening, and distillation strictly inside an entity-split Discovery partition; freeze candidates (keeping undistilled dense models eligible!); certify strictly on independent Confirmation + Shifted Deployment splits with precision-floor controls.
> - **5-Minute Check:** Split at the entity level, log exact scored-position denominators, and rerun any small mechanistic perturbation in FP32 to verify it sits comfortably above 1 ULP.

#### Opening Failure & Intuition

Four real illusions — every single one caught directly in our own preregistered audits — show how easily smart engineers fool themselves:

1. **Row-splitting instead of entity-splitting (`40.6×` illusion):** Splitting child transactions instead of parent customers on pure noise (`REL-PARENT-06`) produced a fake validation MSE of **`0.0246`** vs. true unseen-parent MSE **`1.000`**!
2. **Mandatory low-rank distillation (`95%` signal loss):** On a genuinely *dense* isotropic quadratic signal $Y = (\|Z\|^2 - d)/\sqrt{2d}$ ($d = 40$, `NEURAL-DISTILL-04`), Eckart–Young proves **every rank-$r$ distilled formula loses at least $1 - r/d$ variance**: forcing rank-2 distillation crashed $R^2$ from **`0.9974 → 0.0478`**, throwing away a real discovery!
3. **The Wrong-Denominator Trap (`2,040` vs. `4,096`):** In our early GGUF calibration probes, nominal calibration logs reported `4,096` input tokens across 8 windows of length 512. Auditing exact top-1 agreement fractions (`1797/2040 = 88.088%`, `1821/2040 = 89.265%`) revealed that `llama-perplexity` scored only the second half of each window: **`8 × 255 = 2,040` scored positions** — meaning `P99` KL was controlled by just **~20 extreme tokens** across only **8 independent context windows**!
4. **The `BF16` Sub-ULP Precision Illusion (`~450×`–`~890×` fake signal!):** During our 3-way factorial causal-cut experiment on `Qwen/Qwen3.8-27B` (`EXT-13`), evaluating a small single-token perturbation ($\sim 0.004$/element) across a `104 × 5120` suffix in raw `BF16` — where 1 ULP near unity is **`~0.0078125`** — caused cuBLAS GEMM tiling differences alone to produce `‖mlp_u - mlp_s‖ = 0.677` on identical inputs! That noise spuriously inflated our sanity gate (`Gate 3 = 1.34`) and faked a massive non-additive interaction (`I = 1.34`). Switching the 4-layer measured core to **FP32** (keeping exact BF16 prefix states) immediately dropped `Gate 3` **`~450×`** on `M_9` (`1.34 → 0.0030`) and **`~890×`** on `M_8` (`1.34 → 0.0015`), and collapsed the fake interaction to `8.3 × 10⁻⁶`!

#### Exact Mathematics Built From Basics

##### The Four-Certificate Discovery Protocol
To certify any hidden-information discovery with **zero post-selection penalty** (`Theorem 4.4`), separate exploration from confirmation cleanly:

1. **Quarantine at the True Deployment Unit BEFORE Looking:** Partition entities (customers, documents, subjects — NEVER child rows!) into **Discovery**, **Confirmation** (multi-environment), and **Untouched Shifted Deployment**.
2. **Search Freely Inside Discovery Only:** Run arbitrary nonconvex training, Discovery-only empirical whitening $\widehat W = \widehat\Sigma^{-1/2}$ (removing covariance conditioning dependence), cross-fitted baseline subtraction $Y - F(B)$ (second-order product bias $\le \|F - f_0\|_2 \|H - h_0\|_2$), and symbolic distillation. Freeze a small slate of $Q$ candidates — **keeping both distilled probes AND undistilled neural models eligible** so dense signals survive!
3. **Audit Frozen Candidates Across Four Independent Gates:**
   - **Gate I (Matched-Baseline Novelty):** Test residual prediction on matched-baseline pairs ($B_1 = B_2$, where baseline underfitting cancels identically).
   - **Gate II (Directional Concordance):** Exact Clopper–Pearson lower confidence bound on paired ordering above 50%, Bonferroni-adjusted over $Q$ frozen candidates.
   - **Gate III (Cross-Environment Stability):** Confirm consistent direction across distinct environments.
   - **Gate IV (Untouched Shifted Utility):** Verify practical gain on the locked shifted split. Across `666` Clopper–Pearson endpoints in our validation suite, this protocol certified real signals (`51/51` exact, `46/46` empirical, vetoing `dense-Q/rank2` at `LCB = 0.495 < 0.50` while passing `dense-Q/full` at $R^2 = 0.9974$) and passed **`0/18`** pure-null controls!

##### Reporting Hygiene Standards (Applied Throughout Parts V–VI)
- Always log the **exact scored-position denominator** and independent clustering unit (e.g., sequences, not tokens) for bootstrap confidence intervals.
- Always name the **exact paired statistical test** (e.g., exact two-sided binomial sign test vs. Wilcoxon signed-rank test) alongside discordant win/loss counts.
- Once a locked confirmation split has been inspected and used to motivate a new hypothesis or algorithm version, **retire it as a historical certification suite** — never treat post-inspection tuning on the same split as fresh preregistered confirmation.

#### When This Works — and Where It Breaks
- **Strengths:** Completely eliminates p-hacking, entity leakage, low-rank blind spots, and sub-ULP numerical mirages.
- **Limitations & Failure Boundaries:** (1) Strict sample splitting reduces training data available to Discovery; on tiny datasets ($N < 200$), cross-fitting helps estimation but cannot manufacture independent confirmation environments. (2) A passed statistical gate ($p < 0.05$) proves stability on the *tested* distribution, never universal generalization beyond it.

#### Practitioner Checklist & Next Bridge
- **Split at the entity/document level; log exact scored denominators; name every paired test.**
- **Add a zero-perturbation precision control (`Gate 3`) whenever measuring small mechanistic effects in `BF16`/`FP16`.**
- *Next:* Armed with Part IV's experimental hygiene, we pivot in **Part V** from *finding* hidden information to **reshaping and compressing trained neural networks** — uncovering hidden coordinate symmetries, the `0.0004%` attention-sink quantization trap, and what happens when a Transformer loops over its own weights.
