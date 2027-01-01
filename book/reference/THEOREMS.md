# Theorems and proof checks

[Lean coverage by theorem](https://localsymmetry.github.io/hidden-information-book/theorems.html#what-lean-checks) · [How to run the checks](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/NEON.md#reproduce-the-local-checks)

Select a theorem number to read the statement and its assumptions. The short identifiers, such as `ACT.1`, come from the project notes. The chapters leave them out. If a paper or a lab file sends you here with a code, [look it up below](https://localsymmetry.github.io/hidden-information-book/theorems.html#codes-in-the-project-notes). The evidence column distinguishes a proof on the page, a numerical check and a named Lean declaration. The formal check applies to the declaration itself.

[Appendix E](https://localsymmetry.github.io/hidden-information-book/appendix.html#appendix-e-what-the-lean-files-establish) gives the scope of the files. The [chapter source notes](https://localsymmetry.github.io/hidden-information-book/sources.html) trace each result to its antecedents. The [comparison of guarantees](https://localsymmetry.github.io/hidden-information-book/appendix.html#which-guarantee-do-you-need) explains why noise bounds, error correction and random agreement tests call for different arguments.

## I · When a summary determines an answer

| Result | Assumptions and evidence |
|---|---|
| [Theorem 1.1](https://localsymmetry.github.io/hidden-information-book/ch01.html#theorem-1-1) and [Theorem 1.2](https://localsymmetry.github.io/hidden-information-book/ch01.html#theorem-1-2) `U.1-R` | The target must be constant on each fiber. The first-loss test follows the fibers as successive operations merge inputs. Lab A exhibits a collision. |
| [Theorem 1.1](https://localsymmetry.github.io/hidden-information-book/ch01.html#theorem-1-1) `U.2-R` | Two indistinguishable states with target distance $d_Z$ force worst-case error at least $d_Z/2$. A whole fiber can require a larger radius in higher dimensions. |
| [Theorem 2.1](https://localsymmetry.github.io/hidden-information-book/ch02.html#theorem-2-1) `U.2` | Transportation cycles preserve the margins. Lab B computes the double-centered rank in the complete-table example. Fixed zeros, integrality and functional dependencies can change the feasible moves. |
| [Theorem 3.1](https://localsymmetry.github.io/hidden-information-book/ch03.html#theorem-3-1) and [Theorem 3.2](https://localsymmetry.github.io/hidden-information-book/ch03.html#theorem-3-2) `U.2` | The first calculation conditions on a pooled Gaussian sample. The second gives the two inclusions needed for invariance to a specified shift and recovery of the target. The experiments use particular features and data. |

## II · Faults and noise

| Result | Assumptions and evidence |
|---|---|
| [Chapter 4](https://localsymmetry.github.io/hidden-information-book/ch04.html#two-ways-to-count-a-loss) `U.2` | Conditional Shannon entropy gives a supermodular loss of information when coordinates are removed. A largest-fiber count can violate this inequality. |
| [Theorem 5.1](https://localsymmetry.github.io/hidden-information-book/ch05.html#theorem-5-1) `CODE.U1` | With exact coordinate comparisons on any alphabet, $t$ substitutions and $s$ marked erasures require $d_T\ge2t+s+1$. Lab C tests two binary codes. `Signs.lean` and `Recovery.lean` concern related special cases. |
| [Chapter 5](https://localsymmetry.github.io/hidden-information-book/ch05.html#the-records-that-pass-every-check) `CODE.U2-A` | The union bound limits the chance that any tested constraint fails. A proximity guarantee needs additional structure for the family and the distribution of tests. |
| [Study 1](https://localsymmetry.github.io/hidden-information-book/study01.html#polynomial-values-and-multiplicities) `CODE.U3-A` | The binomial expansion gives the Hasse coefficients without division by factorials. Over $\mathbb F_2$ the second coefficient of $X^2$ is one. |
| [Theorem 6.1](https://localsymmetry.github.io/hidden-information-book/ch06.html#theorem-6-1) `U.2-L` | For unrestricted real inputs and Euclidean noise of radius $\delta$, the minimax error is $\delta\lVert BA^\dagger\rVert_2$ if $\ker A\subseteq\ker B$. Otherwise it is infinite. |
| [Study 1](https://localsymmetry.github.io/hidden-information-book/study01.html#sensors-with-different-fields-of-view) `U.5` | The study derives the all-target and fixed-target moment thresholds for independent Gaussian rows with full support in their subspaces. Only positive private cuts need protection. The partition formula assumes every family has private directions. Lab D samples the one-family case. |

## III · What an activation can measure

| Result | Assumptions and evidence |
|---|---|
| [Theorem 8.1](https://localsymmetry.github.io/hidden-information-book/ch08.html#theorem-8-1) `ACT.1` | For a continuous activation on a finite set, vary the weights over the whole space. The proof separates the two parities and then the lines. `silent_parity_decouple` checks the parity step. |
| [Theorem 8.2](https://localsymmetry.github.io/hidden-information-book/ch08.html#theorem-8-2) `ACT.1g+` | A full one-sided power expansion at zero lets a finite dilation identity force a polynomial. `flat_dilation_contraction_zero` checks a contraction step. The log-periodic examples explain why any prescribed finite smoothness can fall short. |
| [Chapter 9](https://localsymmetry.github.io/hidden-information-book/ch09.html) `ACT.2` | Varying the bias separates a finite set for ReLU. A linear gate exchanges pair sums and differences. Bias-free ReLU networks are positively homogeneous. The file checks `silent_gate_iff` and `pos_homog_ray_blind`. |
| [Chapter 10](https://localsymmetry.github.io/hidden-information-book/ch10.html#the-width-of-the-useful-interval) `ACT.3` | For the seven points and continuous weights in this example, the smallest raw singular value scales as $b^{3/2}$. The least eigenvalue of the standardized Gram matrix on zero-sum contrasts scales as $b$. The finite grid is a separate calculation. |
| [Chapters 10](https://localsymmetry.github.io/hidden-information-book/ch10.html) and [11](https://localsymmetry.github.io/hidden-information-book/ch11.html) `ACT.3–4` | `three_point_identities` checks the three-point algebra behind the gain comparison. Lab E also measures parity on a sign cube. Hinge integration, Gaussian Hermite coefficients and Walsh differences use separate assumptions. |

## IV · Learning and tests of a representation

| Result | Assumptions and evidence |
|---|---|
| [Chapter 12](https://localsymmetry.github.io/hidden-information-book/ch12.html) and [13](https://localsymmetry.github.io/hidden-information-book/ch13.html) `U.6` | Fixed-feature flow gives exponential residuals. The scalar logistic equations require decoupled modes in a different model. The gate and shift experiments test predictions about particular training runs. |
| [Theorem 14.1](https://localsymmetry.github.io/hidden-information-book/study02.html#theorem-14-1) `RANK.1` | **Exact KL cost of losing specified ranks in disjoint groups.** Positive finite distributions, ties count. Rival exchange and pooling. |
| [Theorem 14.2](https://localsymmetry.github.io/hidden-information-book/ch14.html#theorem-14-2) `ORDER.1` | **Two orders and the sharp error in a score difference.** Additive content and position, bounded errors. Integrate cyclic differences. |
| [Theorem 14.3](https://localsymmetry.github.io/hidden-information-book/study03.html#theorem-14-3) `MESSAGE.1` | **Near-exact finite messages and a sharp encoder bound.** Fixed context, row-stochastic factors, no bypass. The rigidity conclusion requires equal alphabet sizes. Written proof and `message_bound.py`. |
| [Theorem 14.4](https://localsymmetry.github.io/hidden-information-book/study03.html#theorem-14-4) `PROBE.1` | **A common codebook and transfer to new partners.** Fixed alphabet, no bypass, anonymous reader, uniform path triples. Proof and finite examples in `check_probes.py`. |
| [Study 3](https://localsymmetry.github.io/hidden-information-book/study03.html) `PROBE.2` | **Identical cut responses with different routes.** Explicit graphs and a named internal clamp. Algebra and finite examples. |
| [Study 4](https://localsymmetry.github.io/hidden-information-book/study04.html) `PROBE.3` | **Neuron communities, conditional reselection and transfer.** One Qwen checkpoint and a restricted layer range. Neither refinement cleared the improvement threshold. `labs/community/recount.py` checks four sets of records. |
| [Study 4](https://localsymmetry.github.io/hidden-information-book/study04.html) `PROBE.4` | **Deletion responses can agree on every mask and disagree on a transplant.** Fixed group, reader has access to recipient context. `labs/community/Transfer.md` and `separation.py`. |

## V · Linear readers, quantization and reuse

| Result | Assumptions and evidence |
|---|---|
| [Theorem 15.1](https://localsymmetry.github.io/hidden-information-book/ch15.html#theorem-15-1) `Q.3 / Q.3b` | Balancing uses positive definite Gramians. The rank-$r$ truncation error is the sum of the discarded squared singular values. `OperatorQuotientV2.lean` gives a related ridge identity. |
| [Theorem 15.2](https://localsymmetry.github.io/hidden-information-book/study05.html#theorem-15-2) `READ.1` | **Exact placement of nested feature banks and hard anchors.** Simultaneous linear access on fixed examples. Adapted row basis and allocation. |
| [Theorem 15.3](https://localsymmetry.github.io/hidden-information-book/study05.html#theorem-15-3) `READ.2` | **Minimum energy under two bounded readouts.** Shared free space and charged raw bank. Positive spectral part and shortest lift. |
| [Theorem 15.4](https://localsymmetry.github.io/hidden-information-book/study06.html#theorem-15-4) `EDIT.1` | **Minimum dimension of the error span for a fixed linear edit.** Full Cartesian grid, fixed linear reader and a possibly oblique projector. No norm guarantee. Written proof and exact rational examples in `boundary.py`. |
| [Theorem 15.5](https://localsymmetry.github.io/hidden-information-book/study06.html#theorem-15-5) `RING.1` | **Count common orthogonal blocks from a connected graph of pairs.** At least three supported external legs. Linear arithmetic for bounded ring dimensions. Written proof and `ring.py`. |
| [Theorem 15.6](https://localsymmetry.github.io/hidden-information-book/study07.html#theorem-15-6) `WRITE.1` | **Exact width of a normalized Boolean head.** Both bit writes, exact linear updates. Readout class specified. Written proof and `check_writes.py`. |
| [Theorem 15.7](https://localsymmetry.github.io/hidden-information-book/study07.html#theorem-15-7) `WRITE.2` | **Minimum memory under a polynomial readout.** Both writes, total degree, a nonzero full interaction. Written proof, combinatorial lower bound in `Width.lean` and `check_depth.py`. |
| [Theorem 15.8](https://localsymmetry.github.io/hidden-information-book/study07.html#theorem-15-8) `GAIN.1` | **Sharp gain and head count at minimum gain.** Fixed queries, one bit per slot, bounded values and weight changes, free output constant. Written proof, `check_gain.py` and `check_tied.py`. |
| [Theorem 15.9](https://localsymmetry.github.io/hidden-information-book/study08.html#theorem-15-9) `STACK.1` | **Recovering a task through a stack.** Linear system or local derivatives, Euclidean disturbance budget. Written proof and `check_composition.py`. |
| [Theorem 15.10](https://localsymmetry.github.io/hidden-information-book/study08.html#theorem-15-10) `STACK.2` | **Collision under reordered residual updates.** Closed shears, independent coordinate errors. Exact construction, lab and `check_composition.py`. |
| [Theorem 15.11](https://localsymmetry.github.io/hidden-information-book/study08.html#theorem-15-11) `KEEP.1` | **When to finish a pair.** Bilinear trees, independent inputs, fixed clean power and isotropic noise. Written proof, lab and `check_selectivity.py`. |
| [Theorem 15.12](https://localsymmetry.github.io/hidden-information-book/study08.html#theorem-15-12) `KEEP.2` | **The sibling test.** Exact task, full-support product inputs, independent isotropic perturbations. Written proof and `check_selectivity.py`. |
| [Theorem 15.13](https://localsymmetry.github.io/hidden-information-book/study08.html#theorem-15-13) `KEEP.3` | **The cost of sharing keys.** Fixed width, common contrast grid and additive noise on queries and key differences. Factorization, lab and `check_selectivity.py`. |
| [Theorem 15.14](https://localsymmetry.github.io/hidden-information-book/study09.html#theorem-15-14) `PATH.1` | **Three commands force the shared computation.** Continuous bottleneck, anchored common path, independent blocks. Written proof and lab. |
| [Theorem 15.15](https://localsymmetry.github.io/hidden-information-book/study09.html#theorem-15-15) `PATH.2` | **Overlapping sequences force an update.** Tied exposed register, all words of fixed length, all real increments. Proof and finite walk optimizations. |
| [Theorem 15.16](https://localsymmetry.github.io/hidden-information-book/study10.html#theorem-15-16) `PATH.3` | **The price of reading an address.** Adaptive convex mixtures, bounded ratios, worst-case disturbances after pooling. Proof, lab and `check_overlap.py`. |
| [Theorem 15.17](https://localsymmetry.github.io/hidden-information-book/study10.html#theorem-15-17) `CELL.1` | **Two reads force a star.** Minimum continuous storage, late sign, two adaptive reads. Written proof and `Star.lean` for counting. |
| [Theorem 15.18](https://localsymmetry.github.io/hidden-information-book/study10.html#theorem-15-18) `CELL.2` | **The cost of avoiding the center.** Fixed pairs, unit balls, uniform error and a gain bound. Proof, lab and `check_cells.py`. |
| [Theorem 15.19](https://localsymmetry.github.io/hidden-information-book/study10.html#theorem-15-19) `CELL.3` | **One more command.** Full real domain, matching width, tied updates, common endpoints. Proof and one-length counterexample. |
| [Theorem 16.1](https://localsymmetry.github.io/hidden-information-book/ch16.html#theorem-16-1) `Q.DISC-A` | Transform the metric and carry the codebook along with the coordinates for exact nearest-codeword projection. The native encoder comparisons in Chapter 16 also change grouping or weight tying. |
| [Chapter 16](https://localsymmetry.github.io/hidden-information-book/ch16.html) `Q.2 / Q.2b / Q.8` | The Schur complement measures best linear residual variance. The compensation identity applies to the stated quadratic loss. The companion file checks the two-dimensional Kronecker loss and a two-dimensional geometric mean construction. |
| [Theorem 17.1](https://localsymmetry.github.io/hidden-information-book/ch17.html#theorem-17-1) `Q.2-PULLBACK / SINK` | Weights proportional to the group bounds minimize the derived upper bound. The calibration weights in the experiment were chosen by hand, without measuring these bounds. Lab F shows how changing a weight changes the codeword. |
| [Theorem 17.2](https://localsymmetry.github.io/hidden-information-book/ch17.html#theorem-17-2) `Q.MARGIN / Q.KL-FLIP` | Moving the winning probability to a tie with the closest rival has an exact KL cost. `verify_edition2_labs.py` checks the three-option example. |
| [Theorem 17.3](https://localsymmetry.github.io/hidden-information-book/ch17.html#theorem-17-3) `Q.RD` | Uniform loss error at most $\epsilon$ over the same feasible set bounds allocation regret by $2\epsilon$. The observed regressions alone do not identify their cause. |
| [Study 11](https://localsymmetry.github.io/hidden-information-book/study11.html) `L.1 / L.2 / L.4 / Q.10` | The study gives a spherical step, a rank obstruction and a coherence ratio between 0 and $T$ for nonzero total step energy. A ratio above one indicates positive net cross terms. |
| [Theorem 18.1](https://localsymmetry.github.io/hidden-information-book/study11.html#theorem-18-1) `U.L3` | **Partial regression for alternating tables.** The Frisch–Waugh–Lovell calculation holds the index stream fixed. Lab G packs 17 indices in nine bytes. [Collision.lean](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/chapter18/Collision.lean) checks the example over all tied assignments. |
| [Theorem 18.2](https://localsymmetry.github.io/hidden-information-book/ch18.html#theorem-18-2) `U.L4` | **A stopping rule for a toy drift model.** Least-squares variance and compulsory drift are assumed independent, and their costs are added. The sum gives the threshold. This is not a rule for choosing the depth of a transformer. Lab H searches a finite grid. |
| [Theorem 18.3](https://localsymmetry.github.io/hidden-information-book/study11.html#theorem-18-3) `READ.3` | **Two-group fair PCA.** Apply the published result of Tantipongpipat and colleagues to two normalized maps. The proof covers tied eigenvalues. No power cap is imposed. |
| [Theorem 18.4](https://localsymmetry.github.io/hidden-information-book/study11.html#theorem-18-4) `READ.4` | **One channel under joint limits.** Convert each bounded fit to a required cosine, then use the two-signal geometry of multicast beamforming. The lab checks unequal gains and error budgets. |
| [Theorem 18.5](https://localsymmetry.github.io/hidden-information-book/study13.html#theorem-18-5) `LOOP.5` | **One key across passes.** Use the logistic loss identity in Patrini and colleagues. Add the signed changes before maximizing over one fixed sign per group. Independent signs across groups make the bound exact. |
| [Theorem 18.6](https://localsymmetry.github.io/hidden-information-book/study14.html#theorem-18-6) `LOOP.6` | **When the endpoint mixture wins.** The perspective construction gives a sufficient curvature test in the relative logits. The check covers each stored incoming state separately. A common mixing weight need not work. |
| [Theorem 18.7](https://localsymmetry.github.io/hidden-information-book/study14.html#theorem-18-7) `LOOP.7` | **Room to change the winner.** Logarithmic pooling and interval dominance give the choice test. With fixed positive answer masses the proof also gives the exact cost of protecting full loss. Equality in the winner test allows only a tie. |

## VI · What a cache must keep

| Result | Assumptions and evidence |
|---|---|
| [Theorem 19.1](https://localsymmetry.github.io/hidden-information-book/ch19.html#theorem-19-1) `KV.U1-E` | For finite nonempty caches with positive masses, cross-multiply the two attention ratios and group equal projected key sums. Restricting the queries changes the test. |
| [Chapter 19](https://localsymmetry.github.io/hidden-information-book/ch19.html) `KV.U1a+ / MOM.3` | `tv_chord_bound` and `cubic_peak` cover the total variation and scalar cubic bounds. The local moment fit uses the rank of a cross-covariance and unrestricted virtual slots. |
| [Chapter 20](https://localsymmetry.github.io/hidden-information-book/ch20.html) `U.L2 / S.5` | The measured shift between recurrent and cache paths concerns the stated freezing protocol and scoring positions. It cannot rule out other computations. |
| [Chapter 20](https://localsymmetry.github.io/hidden-information-book/ch20.html#fig-cache_swap) `PA-AM / GQA` | Prior-centered fitting depends on calibration queries. `coupled_eb_gqa_elimination` concerns one elimination step. The combined selector and frozen-value results are measurements. |
| [Theorem 21.1](https://localsymmetry.github.io/hidden-information-book/ch21.html#theorem-21-1) `KV.U2 / KV.U2-R` | For $K$ orthonormal values and $1\le b\le K$ shared value rows, the RMS lower bound is $\lambda\sqrt{(K-b)/K}$ on the specified retrieval queries. Lab I attains it. The bit and covering bounds have different hypotheses. |
| [Chapter 21](https://localsymmetry.github.io/hidden-information-book/ch21.html) `KV.U1 / KV.U2` | `four_axis_error_composition` joins four bounds by the triangle inequality. `calibration_nullspace_minimax` treats a target hidden from calibration. Neither determines the cost of natural contexts. |

## Codes in the project notes

Each code names one step of an argument. The table gives the place where the book explains it.

| Code | Where | Section |
|---|---|---|
| `U.1-R`, `U.2-R` | Chapter 1 | [Theorem 1.1](https://localsymmetry.github.io/hidden-information-book/ch01.html#theorem-1-1) |
| `CODE.U1` | Chapter 5 | [Theorem 5.1](https://localsymmetry.github.io/hidden-information-book/ch05.html#theorem-5-1) |
| `CODE.U2-A` | Chapter 5 | [The records that pass every check](https://localsymmetry.github.io/hidden-information-book/ch05.html#the-records-that-pass-every-check) |
| `U.2-L` | Chapter 6 | [Theorem 6.1](https://localsymmetry.github.io/hidden-information-book/ch06.html#theorem-6-1) |
| `ACT.1`, `ACT.MASTER` | Chapter 8 | [Theorem 8.1](https://localsymmetry.github.io/hidden-information-book/ch08.html#theorem-8-1) |
| `ACT.1a` | Chapter 8 | [Cancellation between lines](https://localsymmetry.github.io/hidden-information-book/ch08.html#cancellation-between-lines) |
| `ACT.1g+`, `ACT.1g++`, `ACT.ORDINARY` | Chapter 8 | [Theorem 8.2](https://localsymmetry.github.io/hidden-information-book/ch08.html#theorem-8-2) |
| `ACT.1d`, `ACT.1l`, `ACT.1c`, `ACT.1h`, `ACT.1i`, `ACT.1e` | Chapter 8 | [The smoothness assumption](https://localsymmetry.github.io/hidden-information-book/ch08.html#the-smoothness-assumption) |
| `ACT.2a` | Chapter 9 | [Moving a threshold between two projections](https://localsymmetry.github.io/hidden-information-book/ch09.html#moving-a-threshold-between-two-projections) |
| `ACT.2b`, `ACT.3g` | Chapter 9 | [Does a single fixed bias suffice?](https://localsymmetry.github.io/hidden-information-book/ch09.html#does-a-single-fixed-bias-suffice) |
| `ACT.2c`, `ACT.2d` | Chapter 9 | [The extra measurement supplied by a gate](https://localsymmetry.github.io/hidden-information-book/ch09.html#the-extra-measurement-supplied-by-a-gate) |
| `ACT.2f`, `ACT.2g` | Chapter 9 | [A second hidden layer](https://localsymmetry.github.io/hidden-information-book/ch09.html#a-second-hidden-layer) |
| `ACT.3a`, `ACT.3h–3j` | Chapter 10 | [Best fit with one probe](https://localsymmetry.github.io/hidden-information-book/ch10.html#best-fit-with-one-probe) |
| `ACT.4a` | Chapter 10 | [Three targets on the same three points](https://localsymmetry.github.io/hidden-information-book/ch10.html#three-targets-on-the-same-three-points) |
| `ACT.4` | Chapter 10 | [What can one percent of the inputs change?](https://localsymmetry.github.io/hidden-information-book/ch10.html#what-can-one-percent-of-the-inputs-change) |
| `ACT.3d` | Chapter 11 | [Area weighted by curvature](https://localsymmetry.github.io/hidden-information-book/ch11.html#area-weighted-by-curvature) |
| `ACT.3e` | Chapter 11 | [Degrees under a Gaussian input](https://localsymmetry.github.io/hidden-information-book/ch11.html#degrees-under-a-gaussian-input) |
| `ACT.3f` | Chapter 11 | [A gate and a three-way interaction](https://localsymmetry.github.io/hidden-information-book/ch11.html#a-gate-and-a-three-way-interaction) |
| `ACT.3b` | Chapter 12 | [The time scale of one mode](https://localsymmetry.github.io/hidden-information-book/ch12.html#the-time-scale-of-one-mode) |
| `Q.3`, `Q.3b` | Chapter 15 | [Theorem 15.1](https://localsymmetry.github.io/hidden-information-book/ch15.html#theorem-15-1) |
| `Q.DISC-A` | Chapter 16 | [Theorem 16.1](https://localsymmetry.github.io/hidden-information-book/ch16.html#theorem-16-1) |
| `Q.2` | Chapter 16 | [Compensation across a matrix](https://localsymmetry.github.io/hidden-information-book/ch16.html#compensation-across-a-matrix) |
| `Q.2b` | Chapter 16 | [Which layer gets the extra bit?](https://localsymmetry.github.io/hidden-information-book/ch16.html#which-layer-gets-the-extra-bit) |
| `Q.8` | Chapter 16 | [A rotation and a new pivot order](https://localsymmetry.github.io/hidden-information-book/ch16.html#a-rotation-and-a-new-pivot-order) |
| `Q.2-PULLBACK` | Chapter 17 | [The weight of the first token](https://localsymmetry.github.io/hidden-information-book/ch17.html#the-weight-of-the-first-token) |
| `Q.2-SINK-A` | Chapter 17 | [Giving sequence starts more weight](https://localsymmetry.github.io/hidden-information-book/ch17.html#giving-sequence-starts-more-weight) |
| `Q.2-SINK-B` | Chapter 17 | [Theorem 17.1](https://localsymmetry.github.io/hidden-information-book/ch17.html#theorem-17-1) |
| `Q.KL-FLIP` | Chapter 17 | [Theorem 17.2](https://localsymmetry.github.io/hidden-information-book/ch17.html#theorem-17-2) |
| `Q.MARGIN` | Chapter 17 | [When can a lower KL hide a wrong answer?](https://localsymmetry.github.io/hidden-information-book/ch17.html#when-can-a-lower-kl-hide-a-wrong-answer) |
| `Q.RD` | Chapter 17 | [Theorem 17.3](https://localsymmetry.github.io/hidden-information-book/ch17.html#theorem-17-3) |
| `Q.JOINT` | Chapter 17 | [A choice under a byte budget](https://localsymmetry.github.io/hidden-information-book/ch17.html#a-choice-under-a-byte-budget) |
| `L.4`, `Q.10` | Chapter 18 | [Errors from the same weights](https://localsymmetry.github.io/hidden-information-book/ch18.html#errors-from-the-same-weights) |
| `U.L4-A` | Chapter 18 | [How many passes should we run?](https://localsymmetry.github.io/hidden-information-book/ch18.html#how-many-passes-should-we-run) |
| `U.L4-B` | Chapter 18 | [Theorem 18.2](https://localsymmetry.github.io/hidden-information-book/ch18.html#theorem-18-2) |
| `KV.U1-E` | Chapter 19 | [Theorem 19.1](https://localsymmetry.github.io/hidden-information-book/ch19.html#theorem-19-1) |
| `MMA.2` | Chapter 19 | [Preserving the slope](https://localsymmetry.github.io/hidden-information-book/ch19.html#preserving-the-slope) |
| `MOM.3`, `KV.U1b+`, `MMA.4b`, `MMA.2c` | Chapter 19 | [A second cache joins the first](https://localsymmetry.github.io/hidden-information-book/ch19.html#a-second-cache-joins-the-first) |
| `KV.U1d`, `KV.U1a+` | Chapter 19 | [Deleting a row](https://localsymmetry.github.io/hidden-information-book/ch19.html#deleting-a-row) |
| `KV.U1e` | Chapter 20 | [The part of a value that survives the fit](https://localsymmetry.github.io/hidden-information-book/ch20.html#the-part-of-a-value-that-survives-the-fit) |
| `Q.5` | Chapter 20 | [A bias for each query head](https://localsymmetry.github.io/hidden-information-book/ch20.html#a-bias-for-each-query-head) |
| `KV.U1f`, `Q.6` | Chapter 20 | [Shorter values](https://localsymmetry.github.io/hidden-information-book/ch20.html#shorter-values) |
| `KV.U1g`, `KV.U1g++` | Chapter 20 | [Can a running sum replace a cache?](https://localsymmetry.github.io/hidden-information-book/ch20.html#can-a-running-sum-replace-a-cache) |
| `EXT-13/14B`, `S.5` | Chapter 20 | [What a recurrent layer kept](https://localsymmetry.github.io/hidden-information-book/ch20.html#what-a-recurrent-layer-kept) |
| `KV.U1` | Chapter 21 | [Errors that add](https://localsymmetry.github.io/hidden-information-book/ch21.html#errors-that-add) |
| `KV.U2`, `KV.U2-R`, `KV.U2a`, `KV.U2b`, `KV.U2c`, `KV.U2d` | Chapter 21 | [Theorem 21.1](https://localsymmetry.github.io/hidden-information-book/ch21.html#theorem-21-1) |
| `U.L2-A` | Chapter 21 | [Counting distinguishable answers](https://localsymmetry.github.io/hidden-information-book/ch21.html#counting-distinguishable-answers) |
| `CODE.U3-A` | Study 1 | [Polynomial values and multiplicities](https://localsymmetry.github.io/hidden-information-book/study01.html#polynomial-values-and-multiplicities) |
| `U.5` | Study 1 | [Sensors with different fields of view](https://localsymmetry.github.io/hidden-information-book/study01.html#sensors-with-different-fields-of-view) |
| `U.L3-A` | Study 11 | [Theorem 18.1](https://localsymmetry.github.io/hidden-information-book/study11.html#theorem-18-1) |
| `L.2` | Study 11 | [Equal angles and different work](https://localsymmetry.github.io/hidden-information-book/study11.html#equal-angles-and-different-work) |
| `U.L3-B` | Part V problems | [Problem 5.4](https://localsymmetry.github.io/hidden-information-book/part5-problems.html#problem-5-4) |

## What Lean checks

Lean has checked mathematical steps for **all 45 numbered theorems** and for **the Gaussian family rule U.5**. The author is still comparing the formal statements with the book.

**Partly verified** covers both a checked step and a complete candidate proof awaiting comparison. **Fully verified** requires a complete proof and a human check of the definitions, assumptions and conclusions. **On paper** means we have no matching Lean check on record.

The tables describe the results of separate Lean runs. A proof link in the last column identifies a step you can [rerun from this repository](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/NEON.md#reproduce-the-local-checks). Those files cover parts of 15 numbered results and U.5. The wider checks used Lean 4.33.0. A [combined build with Lean 4.37.1](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/NEON.md#recorded-checks) is still pending.

[Appendix E](https://localsymmetry.github.io/hidden-information-book/appendix.html#appendix-e-what-the-lean-files-establish) describes related proofs. The [axiom audit](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/check.py) checks dependencies. Experiments and questions of priority need separate evidence.

### Reports and measurements

| Result | Lean status | Scope of the check |
|---|---|---|
| [1.1](https://localsymmetry.github.io/hidden-information-book/ch01.html#theorem-1-1) | Partly verified | [Decoder and error bound](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) cover unused readings and the half-distance bound. The extended check also treats unbounded worst-case error. |
| [1.2](https://localsymmetry.github.io/hidden-information-book/ch01.html#theorem-1-2) | Partly verified | [First loss](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) identifies the earliest failing stage and two reachable inputs that it merges. |
| [2.1](https://localsymmetry.github.io/hidden-information-book/ch02.html#theorem-2-1) | Partly verified | Feasible cycles characterize the query on bounded integer tables. A separate rank calculation gives the minimum number of additional measurements on real tables. |
| [3.1](https://localsymmetry.github.io/hidden-information-book/ch03.html#theorem-3-1) | Partly verified | For Gaussian rows and integrable, conditionally centered noise, the pooled mean leaves the conditional expectation unchanged given length. The minimum risk calculation allows random lengths. |
| [3.2](https://localsymmetry.github.io/hidden-information-book/ch03.html#theorem-3-2) | Partly verified | The [two inclusions](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) characterize nuisance removal and recovery. The finite-risk calculation gives the exact condition for a shift to increase squared error. |
| [5.1](https://localsymmetry.github.io/hidden-information-book/ch05.html#theorem-5-1) | Partly verified | The distance threshold works in both directions. Below it, two states with different targets can give the same damaged reading. |
| [6.1](https://localsymmetry.github.io/hidden-information-book/ch06.html#theorem-6-1) | Partly verified | The lower bound allows nonlinear decoders. The pseudoinverse attains the finite optimum. Failure of the kernel condition gives unbounded error. |
| [U.5](https://localsymmetry.github.io/hidden-information-book/study01.html#sensors-with-different-fields-of-view) | Partly verified | The [count for one cut](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) extends to the Gaussian moment criterion after erasures. The checks distinguish divergence at the threshold from almost sure recovery at order zero. |

### Activations and readers

| Result | Lean status | Scope of the check |
|---|---|---|
| [8.1](https://localsymmetry.github.io/hidden-information-book/ch08.html#theorem-8-1) | Partly verified | The [parity and origin checks](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/ActivationStructure.lean) extend to the line polynomials, tensor cancellations and converse for continuous activations. |
| [8.2](https://localsymmetry.github.io/hidden-information-book/ch08.html#theorem-8-2) | Partly verified | The [dilation lemmas](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/ActivationStructure.lean) extend to the polynomial or dilation-independence alternative on the whole half-line, given the full expansion at zero. |
| [14.1](https://localsymmetry.github.io/hidden-information-book/study02.html#theorem-14-1) | Partly verified | The [multiplier inequality](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/CorePool.lean) is one step. Separate checks cover the choice of rivals, the two pooling rules and both divergence minima. |
| [14.2](https://localsymmetry.github.io/hidden-information-book/ch14.html#theorem-14-2) | Partly verified | The [signed errors and row costs](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) give the bound for specified coefficients. The cycle calculation derives the coefficients, reconstruction and sharp error for each chosen pair. |
| [14.3](https://localsymmetry.github.io/hidden-information-book/study03.html#theorem-14-3) | Partly verified | The success bound, the permutation of symbols and the sharp encoder bound hold under the stated finite-message assumptions. |
| [14.4](https://localsymmetry.github.io/hidden-information-book/study03.html#theorem-14-4) | Partly verified | Overlapping uniform triples force one permutation below the error threshold. A boundary example checks why the inequality is strict. |

### Coordinates and memory

| Result | Lean status | Scope of the check |
|---|---|---|
| [15.1](https://localsymmetry.github.io/hidden-information-book/ch15.html#theorem-15-1) | Partly verified | The [cost bounds](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) extend to a single change of coordinates attaining both minima and to the expected error of deleting coordinates before mixing. |
| [15.2](https://localsymmetry.github.io/hidden-information-book/study05.html#theorem-15-2) | Partly verified | The span condition and every suffix rank bound are necessary. A construction shows that together they suffice. |
| [15.3](https://localsymmetry.github.io/hidden-information-book/study05.html#theorem-15-3) | Partly verified | The stacked rank gives the minimum width. At that width the checks give the least energy and the unique optimal Gram matrix. |
| [15.4](https://localsymmetry.github.io/hidden-information-book/study06.html#theorem-15-4) | Partly verified | A dimension bound applies to any linear edit of the permitted rank. A projection attains it. |
| [15.5](https://localsymmetry.github.io/hidden-information-book/study06.html#theorem-15-5) | Partly verified | After unused directions are removed, the pair equations on a connected graph count the finest simultaneous orthogonal blocks. |
| [15.6](https://localsymmetry.github.io/hidden-information-book/study07.html#theorem-15-6) | Partly verified | The checks give both minimum widths under fixed linear writes. Even arbitrary readers need as many features as the construction with one division. |
| [15.7](https://localsymmetry.github.io/hidden-information-book/study07.html#theorem-15-7) | Partly verified | The [finite cover count](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Width.lean) extends to the lower bound, construction and equality cases for linear writes. The checked result assumes at least one bit, as in 15.6. |
| [15.8](https://localsymmetry.github.io/hidden-information-book/study07.html#theorem-15-8) | Partly verified | The checks give the minimum gain for exact parity and distinguish the head count at that gain from the count with unrestricted gain. |

### Noise and shared computation

| Result | Lean status | Scope of the check |
|---|---|---|
| [15.9](https://localsymmetry.github.io/hidden-information-book/study08.html#theorem-15-9) | Partly verified | The stack bound allows nonlinear decoders. One linear reader attains the minimum and separates the signal cost from the extra cost of a common reader. |
| [15.10](https://localsymmetry.github.io/hidden-information-book/study08.html#theorem-15-10) | Partly verified | The median formula gives the first collision. The checks exclude smaller budgets and construct a collision at equality. |
| [15.11](https://localsymmetry.github.io/hidden-information-book/study08.html#theorem-15-11) | Partly verified | The comparison covers all 15 labeled trees, the error difference and the tie at the crossover. The check of the optimum leaves the exact cost of a mismatched pair for separate review. |
| [15.12](https://localsymmetry.github.io/hidden-information-book/study08.html#theorem-15-12) | Partly verified | Under full support and positive variances, both directions of the sibling test hold. The checks connect independent disturbances on one space to the product integral. |
| [15.13](https://localsymmetry.github.io/hidden-information-book/study08.html#theorem-15-13) | Partly verified | The stacked rank decides feasibility. Equality of the Gram matrices decides whether sharing is free. Noise laws may vary across the grid with the required moments fixed. |
| [15.14](https://localsymmetry.github.io/hidden-information-book/study09.html#theorem-15-14) | Partly verified | The shared computation and the invertible recoding of each block follow on the full space and on products of open balls. |
| [15.15](https://localsymmetry.github.io/hidden-information-book/study09.html#theorem-15-15) | Partly verified | The surjectivity argument gives the distinct bounds for length two and longer words. Examples attain both constants. |

### Addresses and approximation

| Result | Lean status | Scope of the check |
|---|---|---|
| [15.16](https://localsymmetry.github.io/hidden-information-book/study10.html#theorem-15-16) | Partly verified | The one-head and multiple-head minimax bounds allow continuous weights that depend on packet contents. Two heads attain the multiple-head optimum. |
| [15.17](https://localsymmetry.github.io/hidden-information-book/study10.html#theorem-15-17) | Partly verified | The [star count](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Star.lean) is the graph step. The continuity argument now covers adaptive readers allowed to stop after fewer than two reads and forces fixed pairs. |
| [15.18](https://localsymmetry.github.io/hidden-information-book/study10.html#theorem-15-18) | Partly verified | The [forest count](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Star.lean) extends to the approximation criterion, the exact star condition and the Lipschitz error bound. The checks also treat repeated pairs. |
| [15.19](https://localsymmetry.github.io/hidden-information-book/study10.html#theorem-15-19) | Partly verified | Surjectivity gives the uniform bound for one more command. At zero error the reader is a homeomorphism. |
| [16.1](https://localsymmetry.github.io/hidden-information-book/ch16.html#theorem-16-1) | Partly verified | The [nearest-set equivalence](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Rounding.lean) includes ties. The additional calculation identifies the transported quadratic cost. |
| [17.1](https://localsymmetry.github.io/hidden-information-book/ch17.html#theorem-17-1) | Partly verified | The weighted loss bound and the unique minimizing allocation hold with the stated positivity conditions. Zero sensitivity is a separate boundary case. |
| [17.2](https://localsymmetry.github.io/hidden-information-book/ch17.html#theorem-17-2) | Partly verified | The minimum forward divergence over the simplex occurs when the leader ties the runner-up. The checks include competitors on the boundary. |
| [17.3](https://localsymmetry.github.io/hidden-information-book/ch17.html#theorem-17-3) | Partly verified | The [regret bound](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) uses one feasible set. The extended check relates pointwise error to the supremum and includes an example attaining the bound. |

### Repeated computation

| Result | Lean status | Scope of the check |
|---|---|---|
| [18.1](https://localsymmetry.github.io/hidden-information-book/study11.html#theorem-18-1) | Partly verified | For fixed indices and unrestricted tables, projection gives the gain from alternating two tables and the exact test for positive gain. |
| [18.2](https://localsymmetry.github.io/hidden-information-book/ch18.html#theorem-18-2) | Partly verified | The [stopping rule](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) starts from the risk formula. The probability calculation now derives that formula from the model and checks ties and zero drift. |
| [18.3](https://localsymmetry.github.io/hidden-information-book/study11.html#theorem-18-3) | Partly verified | For two normalized reader losses, the top eigenvalue sum gives the optimum over orthogonal projectors of the required rank. |
| [18.4](https://localsymmetry.github.io/hidden-information-book/study11.html#theorem-18-4) | Partly verified | The reach and angle constraints give a necessary and sufficient test for a single channel, including the boundary between the two reach formulas. |
| [18.5](https://localsymmetry.github.io/hidden-information-book/study13.html#theorem-18-5) | Partly verified | Keeping one sign per group across all passes gives the largest loss change for both pair loss and full loss. |
| [18.6](https://localsymmetry.github.io/hidden-information-book/study14.html#theorem-18-6) | Partly verified | The curvature condition implies an endpoint mixture that preserves the odds and strictly raises both probabilities. The check allows either sign of the margin derivative. |
| [18.7](https://localsymmetry.github.io/hidden-information-book/study14.html#theorem-18-7) | Partly verified | With positive input probabilities, the checks cover zero proposed shares, the loss criterion and a strict change of winner. An example with a zero input lies outside this theorem. |

### Cache limits

| Result | Lean status | Scope of the check |
|---|---|---|
| [19.1](https://localsymmetry.github.io/hidden-information-book/ch19.html#theorem-19-1) | Partly verified | Grouping equal projected sums gives both directions of the test and extends equality from a relatively open set to the whole subspace. |
| [21.1](https://localsymmetry.github.io/hidden-information-book/ch21.html#theorem-21-1) | Partly verified | The checks treat external covers, independent symbols, shared value rank and the [calibration bound](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/ActivationStructure.lean) separately. The [response gap and swap](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/ResponseGap.lean) concern the worked example. |
