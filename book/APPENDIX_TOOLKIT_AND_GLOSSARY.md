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

| Technical Term | Plain-English Translation | First Met |
|---|---|---|
| **Fiber** $M^{-1}(y)$ | Bucket of all distinct raw realities producing the exact same summary $y$. | Ch. 1 |
| **Quotient** $\mathcal{A}/E_M$ | The simplified world obtained by gluing every fiber into a single point. | Ch. 1, 8 |
| **Transportation cycle** | Alternating $+1, -1, +1, -1$ rectangle in a table that leaves all row/column sums untouched. | Ch. 2 |
| **Double centering** $P_I C P_J$ | Subtracting row means and column means to strip away purely additive effects. | Ch. 2, 18 |
| **Walsh basis** $\chi_S(X)$ | Orthogonal products of binary $\pm 1$ features exposing hidden interactions (XOR, parity). | Ch. 4, 11 |
| **Proximity-gap guarantee** | Theorem separating common structured agreement from bounded random-probe false positives. | Ch. 5 |
| **Hasse derivative** $D^{[j]}f$ | Coefficient of $T^j$ in $f(X+T)$ — agrees with $f^{(j)}/j!$ over $\mathbb{R}$, survives mod-2 arithmetic! | Ch. 5 |
| **Saturated core** $S_*$ | Bottleneck subset maximizing excess rows minus subspace dimension ($b(S) - \dim W(S)$). | Ch. 6 |
| **DIP** | *Dilation-Independent modulo Polynomials* — stretched copies $f(rs)$ never collapse to a polynomial. | Ch. 8 |
| **Euler–Cauchy module** | Finite-dimensional stretch space spanned by power/log-power curves $s^\lambda(\log s)^k$. | Ch. 8 |
| **Radon curvature transfer** | Twice integrating by parts: $\int \phi\,d\nu_w = \int H_w(s)\phi''(s)\,ds$. | Ch. 11 |
| **Hermite polynomials** $\operatorname{He}_k$ | Orthogonal polynomials under the standard normal bell curve. | Ch. 11 |
| **Riccati ODE** | Matrix differential equation $\dot C = DC + CD - 2C^2$ governing logistic feature competition. | Ch. 13 |
| **Gauge symmetry** | Coordinate change $(W_1, W_2) \mapsto (MW_1, W_2 M^{-1})$ preserving exact real-arithmetic output. | Ch. 15 |
| **Hankel singular values** $\sigma_j$ | Square roots of eigenvalues of $PQ$ — gauge-invariant importance of each internal channel. | Ch. 15 |
| **Schur complement** $S_j$ | Residual variance after optimal linear prediction for centered inputs. For jointly Gaussian inputs this equals the conditional variance. In general the conditional mean may be nonlinear. | Ch. 16 |
| **Woodbury identity** | Exact fast inverse of block-diagonal plus rank-$r$ update $(D + UU^\top)^{-1}$. | Ch. 17 |
| **Kraft prefix code** | Variable-length binary code ($\sum 2^{-\ell_j} \le 1$) packing 4-bit pages at exact `4.000 bpw`. | Ch. 18 |
| **Krylov plateau** | Step where appending further powers $CA^T$ adds no new linearly independent rows to $\mathcal{O}_T$. | Ch. 18 |
| **Tropical limit** | Regime where Softmax collapses from smooth averaging to sharp `max` needle selection. | Ch. 19 |
| **Metric covering number** | Minimum number of $\epsilon$-balls needed to cover all possible query-response functions. | Ch. 21 |

---

## Appendix C — Executable Pure-Python / NumPy Lab Index

Every embedded Python snippet in this book is mechanically executed during build verification (`100% PASS`, deterministic seeds, pure Python stdlib + NumPy/SciPy, `< 1s` each):

| Lab | Chapter | What It Demonstrates Live |
|---|---|---|
| **Lab A** | Ch. 1 | Automatic First-Loss Breakpoint collision finder (`{(2, 1010, 1): [0, 1]}`) |
| **Lab B** | Ch. 2 | Double-centering attribution audit (`rank(P C P, tol=1e-10)` = `0` vs `1`) |
| **Lab C** | Ch. 5 | `[18,13,3]_2` (19 1-error patterns) & `[36,13,6]_2` (667 2-error patterns) fault-tolerant probe banks |
| **Lab D** | Ch. 6 | Gaussian surplus cliff ($r = 0$ Cauchy explosion vs. $r \ge 2$ finite variance) |
| **Lab E** | Ch. 11 | 3-point activation dominance (`1.0000` peaks) & 8-row cube (`ReLU 0`, `tanh` cubic, `SwiGLU` quadratic) |
| **Lab F** | Ch. 17 | The `0.0004%` attention-sink quantization disaster (`0.9849 → 0.0004`) & trace-normalized rescue (`0.9885`) |
| **Lab G** | Ch. 18 | 17-weight 16-level equal-index paired codebook (`T=0.5, R4=3.2 → P=0.0, R4=0.0`, 9 bytes) |
| **Lab H** | Ch. 18 | Monotone $\sigma_{\min}(\mathcal{O}_T)$ yet finite optimal depth $T^\star(\sigma) \in \{20, 12, 7, 4\}$ |
| **Lab I** | Ch. 21 | Smooth `120 → 4` virtual-slot collapse (`err = 0.001461`) vs. tropical `32 → 8` needle wall (`0.8648`) |

---

## Appendix D — Evidence Badges & Honest Seams Table

### D.1 Fixed Evidence Vocabulary
- **`[PROVED]`** — Complete mathematical argument under explicit stated hypotheses.
- **`[FORMALIZED]`** — Linked Lean 4.33 declaration built with `0` errors, `0` warnings, `0` `sorry`, strictly standard axioms (`[propext, Classical.choice, Quot.sound]`). *Never implies the surrounding empirical system satisfies the algebraic hypotheses!*
- **`[NUMERICALLY CHECKED]`** — Deterministic FP64 or exact integer test verified by automated script.
- **`[PREREGISTERED]`** — Hypotheses, splits, budgets, and kill-switches frozen before inspecting locked test data.
- **`[EMPIRICAL]`** — Observed result on real datasets or pretrained LLMs with named comparators and statistical tests.
- **`[COUNTEREXAMPLE]`** — Explicit construction refuting a tempting universal generalization.
- **`[FAILED GATE]`** — Prespecified success criterion NOT met — reported prominently alongside wins!
- **`[OPEN]`** — Unresolved mathematical or empirical question requiring future confirmation.

### D.2 Honest Cross-Domain Seams Table
| Property | Continuous Neural Approximation | Fault-Tolerant Coding | Randomized Structured Agreement |
|---|---|---|---|
| **State geometry** | Real vector spaces | Finite alphabets | Structured families over a specified field/domain |
| **Typical discrepancy** | Euclidean, KL, task margin | Hamming distance | Agreement or proximity event |
| **Failure mechanism** | Singular-value amplification / distortion | Intersecting corruption balls | Lack of a common structured explanation |
| **Recovery guarantee** | Usually approximate ($\varepsilon\|BA^\dagger\|_2$) | Exact ($d_T \ge 2t + s + 1$) | Probabilistic under explicit hypotheses |
| **What does NOT equate** | Singular values $\neq$ Hamming distance; small KL $\neq$ margin/coding cert; Hasse derivative $\neq$ Hessian; observable rank $\neq$ learned reasoning | — | — |

---

## Appendix E — Formal Theorem Index & Lean 4.33 Correspondence

| Family | Key Results | Primary Proof / Formalization Artifact | Scope Boundary Outside Lean |
|---|---|---|---|
| **`U.1–U.2` & `U.1-R/2-R/2-L`** | Fiber-kernel, First-Loss Breakpoint, Two-Fiber Sandwich, Linear Minimax $\varepsilon\|BA^\dagger\|_2$ | Companion monograph + `Filtered.lean` (`LocalSymmetry/gnomon-public`) | Continuous noise laws & empirical shift benchmarks |
| **`CODE.U1–U3`** | $d_T \ge 2t+s+1$, `[18,13,3]_2`, 2-error deletion equivalence, joint agreement, Hasse derivatives | `Signs.lean`, `Recovery.lean` (11 axiom-free decls), Lab C | Specialized finite-field proximity-gap research lives in separate archive |
| **`ACT.MASTER` I–III** | Parity decoupling, One-Sided Dilation Rigidity, gating pullback, deep ReLU ray wall, 3-pt identities | `Vor.Gnomon.ActivationStructure` (22 Lean 4.33 decls) + `Kernels.lean` (17 decls) | Finite ridge cancellation (`ACT.1a`), Euler–Cauchy ODE (`ACT.1c`), Radon (`ACT.3d`) proved on paper + FP64 |
| **`U.5–U.6`** | Saturated-core $q_*(b;\ell)$, Stable Dilworth `30→35→40`, Riccati ODE, SwiGLU leap, 4-Gate FWER | `Budget.lean`, `Price.lean`, `Superposition.lean` (17 decls) + empirical suite | Dynamic gradient-flow ODEs & empirical confirmation runs |
| **`U.7` & `Q.*`** | 2D Kron-GPTQ (`Q.2`), `GL_d` balancing (`Q.3/Q.8`), `Q.DISC-A`, `Q.2-SINK`, `Q.KL-FLIP`, `Q.RD` | `OperatorQuotientV2.lean` + `audit_round3.py` + `Qwen3-4B` v2.1 suite | Native discrete GGML codebooks & LLM benchmarks (incl. `IQ3_XXS` failed gate!) |
| **`L.*` & `U.L1–U.L4`** | Spherical decomposition, `L.4/Q.10` resonance, `U.L2` causal cut, `U.L3` 17-wt paired codebook, `U.L4` horizon | `RecurrentDepthTheorems.lean` (24), `RunStructure.lean` (18), `UniversalLooper` (49 decls = 91 total!) | Full-model multi-layer deployment & open `ADCL` capability experiment |
| **`KV.U1–KV.U2`** | `KV.U1-E`, sharp `KV.U1a+`/`MOM.3`/`KV.U1g++`, `PA-AM`, coupled EB, 4-axis composition, needle floors | `MomentMatchedAttention.lean` + `ActivationStructure.lean` + `Qwen3-4B`/`27B` suites | Natural-Context Low-Complexity Hypothesis remains `[OPEN / EMPIRICAL]` |
