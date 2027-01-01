# Appendix · Calculations, notation and evidence

## Appendix A · Four calculations used throughout the book

### Which answers survive a sum?

Suppose a device reports $y=x_1+x_2$. Adding $h$ to the first input and subtracting $h$ from the second leaves the reading unchanged. It changes the target $u x_1+v x_2$ by $(u-v)h$. The reading determines this target for every pair of real inputs exactly when $u=v$.

In matrix form the invisible changes satisfy $Ah=0$. The condition for a linear target $Bx$ is $\ker A\subseteq\ker B$. When the readings are consistent, the pseudoinverse $A^\dagger$ gives the solution of least norm. Applying $B$ gives the same answer for every solution. [Chapter 6](https://localsymmetry.github.io/hidden-information-book/ch06.html#theorem-6-1) asks how far this answer can move when the reading changes.

### How much does a small step change?

For a twice continuously differentiable function, integrate its derivative over a step of length $h>0$ to get
$$f(x+h)-f(x)-hf'(x)=\int_0^h (h-t)f''(x+t)\,dt.$$
If the absolute second derivative is at most $M$ on the interval, the error of the tangent line is at most $Mh^2/2$. The factor $h^2/2$ is the area of a right triangle. Try $f(x)=x^2$ to see equality. [Chapter 11](https://localsymmetry.github.io/hidden-information-book/ch11.html#fig-hinge_sweep) uses a triangle again to weigh the curvature of an activation.

### What does an average miss?

Take a fair sign $X$ with values $-1,1$. Its mean is zero and its second moment is one. The constant zero has the same mean and second moment zero. The identity $\operatorname{Var}(X)=\mathbb E[X^2]-(\mathbb E X)^2$ tells them apart.

Another way to compare two distributions is to find the event on which their probabilities differ most. For probability vectors $p,q$, collect all the indices with $p_i>q_i$. Their excess equals the shortfall on the remaining indices, so the greatest discrepancy is $\tfrac12\sum_i|p_i-q_i|$. For $(0.6,0.4)$ and $(0.5,0.5)$ this total variation distance is $0.1$.

### What should count as one observation?

Two models answer the same 100 questions. The first alone is right on 12 and the second alone on 8. Their accuracy gap is four percentage points. The paired sign test concerns the 20 disagreements. Under independent fair signs, its two-sided probability of a split at least this uneven is
$$2\sum_{j=0}^{8}\binom{20}{j}2^{-20}\approx 0.503.$$
If several questions depend on the same article, the signs can be correlated. Keep the article together when resampling. The number of articles matters alongside the number of questions.

### Notation by context

| Symbol | Meaning |
|---|---|
| $M(x)$, $B x$ | A measurement and a linear target. In the activation chapters $M_j$ denotes a moment of order $j$. |
| $H_{\rm Sh}(X\mid Y)$ | Conditional Shannon entropy in bits, using base-two logarithms in Chapter 4. |
| $P_{\rm check}$ | The parity-check matrix in Chapter 5. The Python lab transposes it to work with row vectors. |
| $\delta$, $\epsilon$ | Noise radius and sensor gap in Chapter 6. Its minimax calculation uses Euclidean vector norms. |
| $P_v$, $D_v$ | Sum and difference of signed masses at $v$ and $-v$. Fix one orientation before taking the difference. |
| $\mathcal O_\phi$, $\mathcal O_T$ | A family of activation readings and a stack of observations through step $T$ in Chapter 18, respectively. |
| $H_0$, $H_g$ | Input second-moment matrices for all calibration examples or a group $g$. Centering changes these matrices. |
| $D_{\rm KL}(p\Vert q)$ | $\sum_i p_i\log(p_i/q_i)$ in nats for natural logs. Terms with $p_i=0$ contribute zero. If $q_i=0<p_i$ the divergence is infinite. |
| $I_{\rm KL}$ | For positive reference loss, $100(1-K_{\rm new}/K_{\rm ref})$. A positive value means a lower KL loss. |
| pp, bpw, GiB | Percentage points, bits per weight and $2^{30}$ bytes. One decimal GB is $10^9$ bytes. |

## Appendix B · A guide to the vocabulary

Follow a term for a worked example. The [illustrated glossary](https://localsymmetry.github.io/hidden-information-book/glossary.html) collects all the entries and one self-check per chapter.

| Ch. | Term | How to use it |
|---:|---|---|
| 1 | [Fiber](https://localsymmetry.github.io/hidden-information-book/guide01.html#fiber) | List all the inputs that yield one particular reading. |
| 1 | [Quotient](https://localsymmetry.github.io/hidden-information-book/guide01.html#quotient) | Treat all members of a fiber as a single point. |
| 2 | [Transportation cycle](https://localsymmetry.github.io/hidden-information-book/guide02.html#transportation-cycle) | Add and subtract alternately around an even cycle to preserve all margins. Check that counts stay nonnegative. |
| 2 | [Double centering](https://localsymmetry.github.io/hidden-information-book/guide02.html#double-centering) | Subtract the row and column means and add the grand mean back once. |
| 3 | [Positional binding](https://localsymmetry.github.io/hidden-information-book/guide03.html#positional-binding) | Store which event occurred in which position before pooling the events. |
| 4 | [Walsh basis](https://localsymmetry.github.io/hidden-information-book/guide04.html#walsh-basis) | Multiply selected signs together. Under the uniform law on a sign cube, products for different subsets are orthogonal. |
| 5 | [Syndrome](https://localsymmetry.github.io/hidden-information-book/guide05.html#syndrome) | Compute every check on the received word. A single error produces the same pattern whatever message was sent. |
| 5 | [Erasure](https://localsymmetry.github.io/hidden-information-book/guide05.html#erasure) | Mark the missing positions first. Each one costs one unit of distance, while an unknown error costs two. |
| 6 | [Saturated core](https://localsymmetry.github.io/hidden-information-book/guide06.html#saturated-core) | Find the largest collection maximizing the number of rows minus the dimension its families span. |
| 7 | [Antipodal pair](https://localsymmetry.github.io/hidden-information-book/guide07.html#antipodal-pair) | Compare a point with its reflection through the origin. Keep track of distance as well as direction. |
| 8 | [DIP](https://localsymmetry.github.io/hidden-information-book/guide08.html#dip) | At distinct positive scales, no nontrivial finite linear combination of the stretched profiles is a polynomial. |
| 8 | [Euler–Cauchy module](https://localsymmetry.github.io/hidden-information-book/guide08.html#euler-cauchy-module) | On the positive half-line, a finite-dimensional space of dilations can be described with terms $s^\lambda(\log s)^k$, allowing complex powers. |
| 9 | [Positive homogeneity](https://localsymmetry.github.io/hidden-information-book/guide09.html#positive-homogeneity) | For $r>0$ a degree-one map satisfies $F(rx)=rF(x)$. Try two points on one ray. |
| 10 | [Normalized gain](https://localsymmetry.github.io/hidden-information-book/guide10.html#normalized-gain) | Center the target and probe responses. For nonconstant vectors the squared cosine between them is their squared correlation. |
| 11 | [Radon curvature transfer](https://localsymmetry.github.io/hidden-information-book/guide11.html#radon-curvature-transfer) | For a finite signed contrast with zero mass and first moment, integrate its hinge response against the second derivative of a smooth probe. |
| 11 | [Hermite polynomials](https://localsymmetry.github.io/hidden-information-book/guide11.html#hermite-polynomials) | Under a standard normal law, divide the probabilists’ polynomial $\operatorname{He}_k$ by $\sqrt{k!}$ for unit norm. |
| 12 | [Eigenmode](https://localsymmetry.github.io/hidden-information-book/guide12.html#eigenmode) | In fixed-feature gradient flow, a residual in one eigendirection decays exponentially at its eigenvalue. A zero rate leaves it unchanged. |
| 13 | [Riccati equation](https://localsymmetry.github.io/hidden-information-book/guide13.html#riccati-equation) | The derivative depends quadratically on the unknown. In the commuting example each coefficient follows a scalar logistic equation. |
| 14 | [Intervention](https://localsymmetry.github.io/hidden-information-book/guide14.html#intervention) | Change a specified part of the computation and score the new answer against a prediction made before the change. |
| 15 | [Gauge symmetry](https://localsymmetry.github.io/hidden-information-book/guide15.html#gauge-symmetry) | Insert an invertible change of coordinates and its inverse between adjacent linear maps, preserving their product. |
| 15 | [Hankel singular values](https://localsymmetry.github.io/hidden-information-book/guide15.html#hankel-singular-values) | Take square roots of the eigenvalues of the product of the two Gramians in a factorization. |
| 16 | [Schur complement](https://localsymmetry.github.io/hidden-information-book/guide16.html#schur-complement) | In a centered covariance matrix, elimination gives the residual variance after best linear prediction. For jointly Gaussian inputs it also gives the conditional variance. |
| 17 | [Woodbury identity](https://localsymmetry.github.io/hidden-information-book/guide17.html#woodbury-identity) | Invert a low-rank update by solving a smaller system, provided the required inverses exist. |
| 18 | [Prefix code](https://localsymmetry.github.io/hidden-information-book/guide18.html#prefix-code) | Kraft’s inequality $\sum_j2^{-\ell_j}\le1$ tests whether the proposed binary lengths are possible. Count padding and metadata separately. |
| 18 | [Krylov subspace](https://localsymmetry.github.io/hidden-information-book/guide18.html#krylov-subspace) | In a fixed linear recurrence, append observations $C A^t$ until the next block adds no row directions. |
| 19 | [Tropical limit](https://localsymmetry.github.io/hidden-information-book/guide19.html#tropical-limit) | Scale up the scores. Softmax concentrates on the maximizers. A tie can leave more than one slot active. |
| 20 | [Calibration nullspace](https://localsymmetry.github.io/hidden-information-book/guide20.html#calibration-nullspace) | Look for a change in stored values that leaves all calibration answers unchanged. Try a new query. |
| 21 | [Covering number](https://localsymmetry.github.io/hidden-information-book/guide21.html#covering-number) | Count the fewest balls of a given radius needed to cover the responses in the stated metric. |

## Appendix C · Nine Python labs

Run `python labs/run_all_book_labs.py` from the repository root with NumPy installed. Each link leads to the code in the chapter. Try changing one input before reading the result.

| Lab | What to change | What to compare |
|---|---|---|
| [A · Ch. 1](https://localsymmetry.github.io/hidden-information-book/ch01.html#lab-a) | Exchange the two merchants. | The feature bucket `(2, 1010, 1)` contains labels 0 and 1. |
| [B · Ch. 2](https://localsymmetry.github.io/hidden-information-book/ch02.html#lab-b) | Replace an additive score with a product. | At tolerance $10^{-10}$ the centered rank changes from 0 to 1. |
| [C · Ch. 5](https://localsymmetry.github.io/hidden-information-book/ch05.html#lab-c) | Double the 18-bit bank using the second set of checks. | The first corrects all 19 patterns of at most one error. The second corrects all 667 patterns of at most two errors. |
| [D · Ch. 6](https://localsymmetry.github.io/hidden-information-book/ch06.html#lab-d) | Add rows to a Gaussian design with ten columns. | The median squared amplification falls from about 2.19 at zero surplus to 0.42 at two extra rows. The proof decides which moments exist. |
| [E · Ch. 11](https://localsymmetry.github.io/hidden-information-book/ch11.html#lab-e) | Halve the input scale near zero. | The cubic tanh coefficient drops by about eightfold and the quadratic SwiGLU coefficient by fourfold. |
| [F · Ch. 17](https://localsymmetry.github.io/hidden-information-book/ch17.html#lab-f) | Change the weight of the first token in calibration. | Its attention share is 0.9849 before rounding, 0.0004 with the unweighted choice and 0.9885 with the reweighted choice. |
| [G · Ch. 18](https://localsymmetry.github.io/hidden-information-book/study11.html#lab-g) | Pair two tables while keeping the 17 four-bit indices. | Both index streams take nine bytes. The paired construction reduces the example’s repeated error from 3.2 to zero. |
| [H · Ch. 18](https://localsymmetry.github.io/hidden-information-book/ch18.html#lab-h) | Increase the drift scale through 0, 0.001, 0.01 and 0.1. | Over the first 20 observations, the minimizing depths are 20, 12, 7 and 4. |
| [I · Ch. 21](https://localsymmetry.github.io/hidden-information-book/ch21.html#lab-i) | Halve the step in a 120-to-4 fit. Then try 32 orthogonal retrieval queries with eight shared value rows. | The output error falls from 0.001762 to 0.000442 in the first calculation. The second attains an RMS error of 0.8648, the row bound for those queries. |

## Appendix D · How to read a claim

A label describes the theorem, table or paragraph **right below it**. If that paragraph introduces a table, the label covers the table too. Two labels together mean that both apply. For example, `EMPIRICAL` with `FAILED GATE` marks a measurement that missed its target. Text without a label explains, defines or works through an example.

| Label | Evidence to look for |
|---|---|
| `PROVED` | A derivation under explicit assumptions. |
| `NUMERICALLY CHECKED` | A calculation on specified inputs, with a tolerance when rounding matters. |
| `PREREGISTERED` | A protocol or threshold recorded before scoring. We use this label only where the written plan is public. |
| `EMPIRICAL` | An observation on the data, models and settings tested. |
| `COUNTEREXAMPLE` | An allowed case where a proposed general statement fails. |
| `FAILED GATE` | A prespecified acceptance condition was missed. Other measures may have improved. |
| `OPEN` | A question that the argument or study leaves unsettled. |

### Which guarantee do you need?

| Observation | What can go wrong? | Decisive check |
|---|---|---|
| Linear readings with bounded noise | A tiny reading error can mean a large change in the target. | Check the kernels, then compute $\delta\lVert BA^\dagger\rVert_2$. |
| Symbols with $t$ substitutions and $s$ known erasures | Two different targets can give the same corrupted word. | Require target distance $d_T\ge2t+s+1$. |
| Random agreement tests | Several readings can agree locally without admitting one common explanation. | Use a bound for the particular test, field and family. |
| A rounded model’s predictions | A small mean KL loss can hide a changed decision. | Check the margin and the paired answers on the task. |

## Appendix E · What the Lean files establish

The [proof index](https://localsymmetry.github.io/hidden-information-book/theorems.html#what-lean-checks) records Lean checks for all 45 numbered theorems and the Gaussian family rule U.5. The author is comparing the formal statements with the book. A proof about a particular code, for instance, would leave a claim about all codes open.

The public files cover steps for 15 numbered theorems and U.5. The [wider checks](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/NEON.md#recorded-checks) used separate runs on Lean 4.33.0. The combined build on Lean 4.37.1 is pending.

The [local audit](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/NEON.md#reproduce-the-local-checks) compiles the public book and lab files with Lean and Mathlib 4.37.1. It checks the axioms of every declaration, including private helpers. The [older log](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/ActivationStructure_lean.log) lists 22 checks from an earlier version of one file. The external project files below have their own build histories.

### Recovery and measurement design

- **Chapters 1 and 3.** [Practitioner.lean](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) gives a decoder on all readings, the metric lower bound, the first merge and the nuisance criterion. The author still needs to compare the formal statements with the text. [`Filtered.lean` · `first_detection`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/invisible-tensors/Filtered.lean#L83) treats the related case of a tensor filtration.
- **Chapter 5.** [`Signs.lean` · `decode`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/nonlinear-kernels/Signs.lean#L155) and `unique` concern a particular signed-query construction. Its check columns carry labels 1 through 14, then 16, 17, 18 and 28. Lab C uses 1 through 18. [`Recovery.lean` · `deletion_iff_unique`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/Recovery.lean#L299) and `four_iff_two` relate injectivity after deletions to uniqueness of the underlying signal. The separate Lean check for 5.1 treats the general distance threshold in both directions. The text also gives the Hasse derivative identity.
- **Chapter 6.** [`Budget.lean` · `minimax`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/nonlinear-kernels/Budget.lean#L425) and [`Price.lean` · `partition_price`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/legal-probes/Price.lean#L159) give combinatorial budget arguments. [`Superposition.lean` · `bank_erasure_cert_30`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/Superposition.lean#L626) and the 34- and 44-row certificates concern erasure constraints. [Study 1](https://localsymmetry.github.io/hidden-information-book/study01.html) gives the Gaussian moment thresholds. The public check counts erasures on one cut. The wider check includes the moment criterion and the separate rank test at order zero. The five-seed measurements come from the project records.

### Activations and learning

- **Chapters 7–11.** [`Kernels.lean` · `silu_kernel`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/nonlinear-kernels/Kernels.lean#L119) and the sigmoid, tanh and gated results in the same file address particular families. The book file contains `silent_parity_decouple`, `origin_vanish_of_antipodal_sum`, `largest_dilation_eventually_nonzero`, `flat_dilation_contraction_zero`, `silent_gate_iff`, `pos_homog_ray_blind` and `three_point_identities`. The wider checks for 8.1 and 8.2 include the tensor conditions and dilation rigidity. The chapters also give the arguments in words and formulas.
- **Chapters 12–14.** The [pooling calculation](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/labs/CorePool.lean) covers the multiplier step of Theorem 14.1. [Practitioner.lean](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) checks the signed error and row costs for 14.2. The wider check derives the coefficient lists from the two presentations and treats sharpness for a specified pair.

### Quantization, recurrence and attention

- **Chapters 15–17.** [`OperatorQuotientV2.lean` · `asymmetric_pa_kronecker_gptq_2d_exact_loss`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/operator-quotient-gauge-quantization/lean/OperatorQuotientV2.lean#L199) addresses the quadratic identity. The same file gives a compensated risk bound, a **two-dimensional** orthogonal GMD construction and a ridge balancing identity. [Rounding.lean](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Rounding.lean) proves both directions of the nearest-set criterion using the cost on the inverse displacement. The wider check identifies the transported quadratic form. For 15.1 the public file gives the cost inequalities and the wider check includes simultaneous attainment and deletion. For 17.3 the public file gives the allocation comparison.
- **Chapter 18.** Chapter 18 and Studies 11–14 give the seven proofs. For 18.2 the local proof starts with the risk formula and checks the earliest minimum, including ties. A separate Lean check derives the formula from the noise model. Labs G and H and the [worked checks](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/chapter18) test examples. The [Ouro Lean files](https://github.com/LocalSymmetry/gnomon-public/tree/main/results/loop-composition/proofs) verify individual algebraic steps. The curvature argument uses calculus and the recorded bounds use interval arithmetic. The [22 December proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/chapter18/Collision.lean) checks the 17-weight example over an ordered field. The wider check for 18.1 treats the general projection identity and the test for positive gain.
- **Chapters 19–21.** [`MomentMatchedAttention.lean` · `mma_virtual_slot_lower_bound`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/gauge-calibrated-kv-compaction/lean/MomentMatchedAttention.lean#L142) bounds the slot count. The subsequent simplex identities assume specified moment conditions. [`OperatorQuotientV2.lean` · `coupled_eb_gqa_elimination`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/operator-quotient-gauge-quantization/lean/OperatorQuotientV2.lean#L917) treats a calibration step. The book file includes `tv_chord_bound`, `cubic_peak`, `calibration_nullspace_minimax` and `four_axis_error_composition`. The last of these is a four-step triangle inequality in a pseudometric. Applying it to a cache requires a bound for each step in that same distance. [ResponseGap.lean](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/ResponseGap.lean) checks the change in a response and a swap attaining the bound in [the four-slot example](https://localsymmetry.github.io/hidden-information-book/ch21.html#the-closest-pair-of-caches).
