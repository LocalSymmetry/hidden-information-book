# APPENDIX — MATHEMATICAL TOOLKIT, GRADUATE-TERM BRIDGE, LAB GUIDE & FORMAL REGISTRY

This reference appendix supports all 21 chapters so that a practitioner armed with linear algebra, calculus, probability, and statistics never hits an unexplained term or an unverified claim.

---

## Appendix A — Four-Prerequisite Toolkit & Book-Wide Notation Guard

### A.1 Core Four Prerequisites Used in Every Proof
1. **Linear Algebra:** Dot products, rank, nullspace $\ker(A)$, Moore–Penrose pseudoinverse $A^\dagger$, Singular Value Decomposition $A = U\Sigma V^\top$, orthogonal projection $P_S$, trace $\operatorname{Tr}$, determinant $\det$, positive semidefinite order $A \succeq B$, and $2 \times 2$ Schur elimination.
2. **Calculus:** Partial derivatives, chain rule, Taylor polynomials with remainder, integration by parts, finite differences $\Delta_h f(x) = f(x+h) - f(x)$, and scalar ordinary differential equations (logistic / Riccati flow).
3. **Probability:** Expectations, variance, covariance, correlation $R^2$, Gaussian and $\chi^2$ distributions, Cauchy–Schwarz inequality, total variation distance $\operatorname{TV}(p, q) = \frac{1}{2}\sum_i |p_i - q_i|$, and KL divergence $D_{\mathrm{KL}}(p \| q) = \sum_i p_i \log(p_i / q_i)$.
4. **Statistics:** Ordinary least squares, ridge regression (prior-anchored dual form), empirical Bayes shrinkage, Clopper–Pearson confidence intervals, Wilcoxon signed-rank and exact binomial sign tests, and sequence-clustered bootstrap.

### A.2 Book-Wide Notation Guard (Zero Symbol Collisions)
- **$H_{\mathrm{Sh}}(X)$, $H_{\mathrm{Sh}}(X \mid Y)$:** Shannon entropy / conditional entropy (Chapter 4).
- **$H_0, H_{\mathrm{sink}}, H_{\mathrm{reg}}$:** Activation covariance / curvature (Hessian) matrices (Chapters 16–17).
- **$P_{\mathrm{check}}$:** Binary parity-check matrix of a fault-tolerant probe code (Chapter 5).
- **$\mathcal{O}_\phi$ / $\mathcal{O}_T$:** Activation probe operator (Ch. 7–8) vs. $T$-step recurrent observability matrix (Ch. 18).
- **$I_{\mathrm{KL}} := 100(1 - K_{\mathrm{new}} / K_{\mathrm{ref}})$:** Signed relative KL improvement (positive = better; negative = loss increase).

---

## Appendix B — Graduate-Term Bridge Table (All 21 Chapters)

Follow any term to a worked example or browse the [illustrated glossary by chapter](https://localsymmetry.github.io/hidden-information-book/glossary.html).

| Technical Term | Plain-English Translation | First Met |
|---|---|---|
| **[Fiber](https://localsymmetry.github.io/hidden-information-book/guide01.html#fiber)** $M^{-1}(y)$ | Bucket of all distinct raw realities producing the exact same summary $y$. | Ch. 1 |
| **[Quotient](https://localsymmetry.github.io/hidden-information-book/guide01.html#quotient)** $\mathcal{A}/E_M$ | The simplified world obtained by gluing every fiber into a single point. | Ch. 1, 8 |
| **[Transportation cycle](https://localsymmetry.github.io/hidden-information-book/guide02.html#transportation-cycle)** | Alternating signs on an even cycle of the row–column graph preserve every margin. A rectangle is the shortest case. | Ch. 2 |
| **[Double centering](https://localsymmetry.github.io/hidden-information-book/guide02.html#double-centering)** $P_I C P_J$ | Subtract the row and column means, then add the grand mean back once. | Ch. 2, 18 |
| **[Walsh basis](https://localsymmetry.github.io/hidden-information-book/guide04.html#walsh-basis)** $\chi_S(X)$ | Orthogonal products of binary $\pm 1$ features exposing hidden interactions (XOR, parity). | Ch. 4, 11 |
| **[Proximity-gap guarantee](https://localsymmetry.github.io/hidden-information-book/guide05.html#proximity-gap)** | Theorem separating common structured agreement from bounded random-probe false positives. | Ch. 5 |
| **[Hasse derivative](https://localsymmetry.github.io/hidden-information-book/guide05.html#hasse-derivative)** $D^{[j]}f$ | Coefficient of $T^j$ in $f(X+T)$ — agrees with $f^{(j)}/j!$ over $\mathbb{R}$, survives mod-2 arithmetic! | Ch. 5 |
| **[Saturated core](https://localsymmetry.github.io/hidden-information-book/guide06.html#saturated-core)** $S_*$ | Inclusion-maximal subset maximizing excess rows minus subspace dimension ($b(S) - \dim W(S)$). | Ch. 6 |
| **[DIP](https://localsymmetry.github.io/hidden-information-book/guide08.html#dip)** | *Dilation-Independent modulo Polynomials* — stretched copies $f(rs)$ never collapse to a polynomial. | Ch. 8 |
| **[Euler–Cauchy module](https://localsymmetry.github.io/hidden-information-book/guide08.html#euler-cauchy-module)** | Finite-dimensional stretch space spanned by power/log-power curves $s^\lambda(\log s)^k$. | Ch. 8 |
| **[Radon curvature transfer](https://localsymmetry.github.io/hidden-information-book/guide11.html#radon-curvature-transfer)** | Twice integrating by parts: $\int \phi\,d\nu_w = \int H_w(s)\phi''(s)\,ds$. | Ch. 11 |
| **[Hermite polynomials](https://localsymmetry.github.io/hidden-information-book/guide11.html#hermite-polynomials)** $\operatorname{He}_k$ | Orthogonal polynomials under the standard normal bell curve. | Ch. 11 |
| **[Riccati ODE](https://localsymmetry.github.io/hidden-information-book/guide13.html#riccati-equation)** | Matrix differential equation $\dot C = DC + CD - 2C^2$ giving independent logistic modes from isotropic initialization in the stated model. | Ch. 13 |
| **[Gauge symmetry](https://localsymmetry.github.io/hidden-information-book/guide15.html#gauge-symmetry)** | Coordinate change $(W_1, W_2) \mapsto (MW_1, W_2 M^{-1})$ preserving exact real-arithmetic output. | Ch. 15 |
| **[Hankel singular values](https://localsymmetry.github.io/hidden-information-book/guide15.html#hankel-singular-values)** $\sigma_j$ | Square roots of eigenvalues of $PQ$ — gauge-invariant importance of each internal channel. | Ch. 15 |
| **[Schur complement](https://localsymmetry.github.io/hidden-information-book/guide16.html#schur-complement)** $S_j$ | Residual variance after optimal linear prediction for centered inputs. For jointly Gaussian inputs this equals the conditional variance. In general the conditional mean may be nonlinear. | Ch. 16 |
| **[Woodbury identity](https://localsymmetry.github.io/hidden-information-book/guide17.html#woodbury-identity)** | Exact fast inverse of block-diagonal plus rank-$r$ update $(D + UU^\top)^{-1}$. | Ch. 17 |
| **[Kraft prefix code](https://localsymmetry.github.io/hidden-information-book/guide18.html#prefix-code)** | Variable-length binary code ($\sum 2^{-\ell_j} \le 1$) packing 4-bit pages at exact `4.000 bpw`. | Ch. 18 |
| **[Krylov plateau](https://localsymmetry.github.io/hidden-information-book/guide18.html#krylov-subspace)** | Step where appending further powers $CA^T$ adds no new linearly independent rows to $\mathcal{O}_T$. | Ch. 18 |
| **[Tropical limit](https://localsymmetry.github.io/hidden-information-book/guide19.html#tropical-limit)** | Regime where Softmax collapses from smooth averaging to sharp `max` needle selection. | Ch. 19 |
| **[Metric covering number](https://localsymmetry.github.io/hidden-information-book/guide21.html#covering-number)** | Minimum number of $\epsilon$-balls needed to cover all possible query-response functions. | Ch. 21 |

---

## Appendix C — Executable Pure-Python / NumPy Lab Index

Every embedded Python snippet in this book is mechanically executed during build verification (`100% PASS`, deterministic seeds, pure Python stdlib + NumPy/SciPy, `< 1s` each):

| Lab | Chapter | What It Demonstrates Live |
|---|---|---|
| **Lab A** | Ch. 1 | Automatic First-Loss Breakpoint collision finder (`{(2, 1010, 1): [0, 1]}`) |
| **Lab B** | Ch. 2 | Double-centering attribution audit (`rank(P C P, tol=1e-10)` = `0` vs `1`) |
| **Lab C** | Ch. 5 | `[18,13,3]_2` (19 1-error patterns) & `[36,13,6]_2` (667 2-error patterns) fault-tolerant probe banks |
| **Lab D** | Ch. 6 | Gaussian surplus cliff ($r = 0$ Cauchy explosion vs. $r \ge 2$ finite second moment of the amplification factor) |
| **Lab E** | Ch. 11 | 3-point activation dominance (`1.0000` peaks) & 8-row cube (`ReLU 0`, `tanh` cubic, `SwiGLU` quadratic) |
| **Lab F** | Ch. 17 | The `0.0004%` attention-sink quantization disaster (`0.9849 → 0.0004`) & trace-normalized rescue (`0.9885`) |
| **Lab G** | Ch. 18 | 17-weight 16-level equal-index paired codebook (`T=0.5, R4=3.2 → P=0.0, R4=0.0`, 9 bytes) |
| **Lab H** | Ch. 18 | Monotone $\sigma_{\min}(\mathcal{O}_T)$ yet finite optimal depth $T^\star(\sigma) \in \{20, 12, 7, 4\}$ |
| **Lab I** | Ch. 21 | Smooth `120 → 4` virtual-slot collapse (`err = 0.001461`) vs. tropical `32 → 8` needle wall (`0.8648`) |

---

## Appendix D — Evidence Badges & Honest Seams Table

### D.1 Fixed Evidence Vocabulary
- **`[PROVED]`** — Complete mathematical argument under explicit stated hypotheses.
- **`[FORMALIZED]`** — A specified mathematical step has a Lean declaration. See Appendix E for its hypotheses, the recorded checks and what remains on paper.
- **`[NUMERICALLY CHECKED]`** — Deterministic FP64 or exact integer test verified by automated script.
- **`[PREREGISTERED]`** — The study reports a plan fixed before evaluation. Check the linked plan, its date and any subsequent deviations. The badge records the study’s account of timing.
- **`[EMPIRICAL]`** — A measured outcome for a stated setup. A project result and a replication by another group carry different evidence.
- **`[COUNTEREXAMPLE]`** — Explicit construction refuting a tempting universal generalization.
- **`[FAILED GATE]`** — Prespecified success criterion NOT met — reported prominently alongside wins!
- **`[OPEN]`** — Unresolved mathematical or empirical question requiring future confirmation.

### D.2 Honest Cross-Domain Seams Table
| Property | Continuous Neural Approximation | Fault-Tolerant Coding | Randomized Structured Agreement |
|---|---|---|---|
| **State geometry** | Real vector spaces | Finite alphabets | Structured families over a specified field/domain |
| **Typical discrepancy** | Euclidean, KL, task margin | Hamming distance | Agreement or proximity event |
| **Failure mechanism** | Singular-value amplification / distortion | Intersecting corruption balls | Lack of a common structured explanation |
| **Recovery guarantee** | Usually approximate ($\varepsilon\lVert BA^\dagger\rVert_2$) | Exact ($d_T \ge 2t + s + 1$) | Probabilistic under explicit hypotheses |
| **What does NOT equate** | Singular values $\neq$ Hamming distance; small KL $\neq$ margin/coding cert; Hasse derivative $\neq$ Hessian; observable rank $\neq$ learned reasoning | — | — |

---

## Appendix E — What the Lean files establish

Use the declaration name to inspect its assumptions. A badge at a chapter opening means that at least one step in the chapter has a formal counterpart. The surrounding proof, data and implementation each need their own checks.

The book’s [Lean source](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/formal/ActivationStructure.lean) contains 26 theorem statements. The [recorded build log](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/formal/ActivationStructure_lean.log) reports axioms for 22 declarations. The counts answer different questions. The links below point to the reviewed versions. This index reports a source inspection and the existing build record. A fresh build of the whole companion archive remains outstanding.

### Recovery and measurement design

- **Chapter 1.** The general factorization and collision argument is on paper. [`Filtered.lean` · `first_detection`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/invisible-tensors/Filtered.lean#L83) treats the related case of a tensor filtration.
- **Chapter 5.** [`Signs.lean` · `decode`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/nonlinear-kernels/Signs.lean#L155) and `unique` concern a particular signed-query construction. [`Recovery.lean` · `deletion_iff_unique`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/Recovery.lean#L299) and `four_iff_two` relate deletion and uniqueness for scalar recovery. The general distance argument and the Hasse derivative identity appear in the text.
- **Chapter 6.** [`Budget.lean` · `minimax`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/nonlinear-kernels/Budget.lean#L425) and [`Price.lean` · `partition_price`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/legal-probes/Price.lean#L159) give combinatorial budget arguments. [`Superposition.lean` · `bank_erasure_cert_30`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/Superposition.lean#L626) and the 34- and 44-row certificates concern erasure constraints. The Gaussian moment law and the 30/35/40-row experiment require separate arguments.

### Activations and learning

- **Chapters 7–11.** [`Kernels.lean` · `silu_kernel`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/nonlinear-kernels/Kernels.lean#L119) and the sigmoid, tanh and gated results in the same file address particular families. The book file contains `silent_parity_decouple`, `origin_vanish_of_antipodal_sum`, `largest_dilation_eventually_nonzero`, `flat_dilation_contraction_zero`, `silent_gate_iff`, `pos_homog_ray_blind` and `three_point_identities`. The smoothness reduction, general ridge argument and Fourier analysis still require the written proofs.
- **Chapters 12–14.** The [pooling calculation](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/labs/CorePool.lean) covers the multiplier step of Theorem 14.1. The learning dynamics, rank selection, cyclic error bound and intervention studies have separate evidence.

### Quantization, recurrence and attention

- **Chapters 15–17.** [`OperatorQuotientV2.lean` · `asymmetric_pa_kronecker_gptq_2d_exact_loss`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/operator-quotient-gauge-quantization/lean/OperatorQuotientV2.lean#L199) addresses the quadratic identity. The same file gives a compensated risk bound, a **two-dimensional** orthogonal GMD construction and a ridge balancing identity. Global codebook behavior and end-to-end losses need empirical checks.
- **Chapter 18.** For the recurrent-depth and paired-codebook claims we rely on the printed arguments and Labs G–H. The reviewed public trees did not supply the cited recurrent-depth modules.
- **Chapters 19–21.** [`MomentMatchedAttention.lean` · `mma_virtual_slot_lower_bound`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/gauge-calibrated-kv-compaction/lean/MomentMatchedAttention.lean#L142) bounds the slot count. The subsequent simplex identities assume specified moment conditions. [`OperatorQuotientV2.lean` · `coupled_eb_gqa_elimination`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/operator-quotient-gauge-quantization/lean/OperatorQuotientV2.lean#L917) treats a calibration step. The book file includes `tv_chord_bound`, `cubic_peak`, `calibration_nullspace_minimax` and `four_axis_error_composition`. Real-model outcomes remain empirical.
