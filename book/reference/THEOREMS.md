# Theorems and proof checks

[Lean coverage by theorem](https://localsymmetry.github.io/hidden-information-book/theorems.html#what-lean-checks) · [How to run the checks](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/NEON.md#reproduce-the-local-checks)

Select a theorem number to read the statement and its assumptions. The short identifiers also appear in the project notes. The evidence column distinguishes a proof on the page, a numerical check and a named Lean declaration. The formal check applies to the declaration itself.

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
| [Chapter 5](https://localsymmetry.github.io/hidden-information-book/ch05.html#polynomial-values-and-multiplicities) `CODE.U3-A` | The binomial expansion gives the Hasse coefficients without division by factorials. Over $\mathbb F_2$ the second coefficient of $X^2$ is one. |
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
| [Theorem 17.1](https://localsymmetry.github.io/hidden-information-book/ch17.html#theorem-17-1) `Q.2-PULLBACK / SINK` | Weights proportional to the group bounds minimize the derived upper bound. The reported calibration weights are empirical. Lab F shows how changing a weight changes the codeword. |
| [Theorem 17.2](https://localsymmetry.github.io/hidden-information-book/ch17.html#theorem-17-2) `Q.MARGIN / Q.KL-FLIP` | Moving the winning probability to a tie with the closest rival has an exact KL cost. `verify_edition2_labs.py` checks the three-option example. |
| [Theorem 17.3](https://localsymmetry.github.io/hidden-information-book/ch17.html#theorem-17-3) `Q.RD` | Uniform loss error at most $\epsilon$ over the same feasible set bounds allocation regret by $2\epsilon$. The observed regressions alone do not identify their cause. |
| [Study 11](https://localsymmetry.github.io/hidden-information-book/study11.html) `L.1 / L.2 / L.4 / Q.10` | The study gives a spherical step, a rank obstruction and a coherence ratio between 0 and $T$ for nonzero total step energy. A ratio above one indicates positive net cross terms. |
| [Theorem 18.1](https://localsymmetry.github.io/hidden-information-book/study11.html#theorem-18-1) `U.L3` | **Partial regression for alternating tables.** The Frisch–Waugh–Lovell calculation holds the index stream fixed. Lab G packs 17 indices in nine bytes. [Collision.lean](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/chapter18/Collision.lean) checks the example over all tied assignments. |
| [Theorem 18.2](https://localsymmetry.github.io/hidden-information-book/ch18.html#theorem-18-2) `U.L4` | **A stopping rule for the stated drift model.** Least-squares variance and compulsory drift have separate costs. Their sum gives the threshold. Lab H searches a finite grid. |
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

## What Lean checks

The two volumes share 45 theorem numbers. The Gaussian family rule U.5 has a separate entry. Follow a number to its statement, or a proof link to the Lean source in this repository.

**On paper** means the argument is in the text. **Partly verified** means Lean has checked a step, or that the formal statement still awaits comparison with the text. We reserve **Fully verified** for a complete formal proof after a human has compared every assumption and conclusion. These labels describe the book’s own Lean files.

[Appendix E](https://localsymmetry.github.io/hidden-information-book/appendix.html#appendix-e-what-the-lean-files-establish) lists related proofs elsewhere. The [audit script](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/check.py) checks which axioms each declaration uses. It cannot check an experimental result or establish priority.

### Reports and measurements

| Result | Lean status | Scope of the check |
|---|---|---|
| [1.1](https://localsymmetry.github.io/hidden-information-book/ch01.html#theorem-1-1) | Partly verified | [Decoder and pair bound](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) include readings outside the image and every uniform error bound. Awaiting statement review. |
| [1.2](https://localsymmetry.github.io/hidden-information-book/ch01.html#theorem-1-2) | Partly verified | [First loss](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) gives the least failing prefix and a pair of reachable inputs. Awaiting statement review. |
| [2.1](https://localsymmetry.github.io/hidden-information-book/ch02.html#theorem-2-1) | On paper | Integer cycle decomposition and minimum rank over real tables are separate claims. |
| [3.1](https://localsymmetry.github.io/hidden-information-book/ch03.html#theorem-3-1) | On paper | Gaussian independence and the minimum risk both need probability theory. |
| [3.2](https://localsymmetry.github.io/hidden-information-book/ch03.html#theorem-3-2) | Partly verified | [Nuisance and target](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) checks the two inclusions. The comparison of expected errors remains. |
| [5.1](https://localsymmetry.github.io/hidden-information-book/ch05.html#theorem-5-1) | On paper | The general error and erasure criterion goes beyond a check of a specific code. |
| [6.1](https://localsymmetry.github.io/hidden-information-book/ch06.html#theorem-6-1) | On paper | Both minimax cases require a proof with arbitrary decoders. |
| [U.5](https://localsymmetry.github.io/hidden-information-book/study01.html#sensors-with-different-fields-of-view) | Partly verified | [One cut after erasures](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) covers row counts. The Gaussian tail and moment thresholds remain. |

### Activations and readers

| Result | Lean status | Scope of the check |
|---|---|---|
| [8.1](https://localsymmetry.github.io/hidden-information-book/ch08.html#theorem-8-1) | Partly verified | [Parity and origin](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/ActivationStructure.lean) cover two reductions. The ridge argument and tensor conditions remain. |
| [8.2](https://localsymmetry.github.io/hidden-information-book/ch08.html#theorem-8-2) | Partly verified | [Dilation lemmas](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/ActivationStructure.lean) cover the dominant scale and flat contraction. The expansion and global conclusion remain. |
| [14.1](https://localsymmetry.github.io/hidden-information-book/study02.html#theorem-14-1) | Partly verified | [Multiplier](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/CorePool.lean) checks one inequality. Group selection and sharpness remain. |
| [14.2](https://localsymmetry.github.io/hidden-information-book/ch14.html#theorem-14-2) | Partly verified | [Signed errors and row costs](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) give attainment for specified coefficients. Derive those coefficients from the cycle. |
| [14.3](https://localsymmetry.github.io/hidden-information-book/study03.html#theorem-14-3) | On paper | The probability bounds, permutation and sharpness all remain. |
| [14.4](https://localsymmetry.github.io/hidden-information-book/study03.html#theorem-14-4) | On paper | The overlap argument must force a common permutation at every site. |

### Coordinates and memory

| Result | Lean status | Scope of the check |
|---|---|---|
| [15.1](https://localsymmetry.github.io/hidden-information-book/ch15.html#theorem-15-1) | Partly verified | [Balancing bounds](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) check two inequalities given the nuclear norm bound. Construction and truncation remain. |
| [15.2](https://localsymmetry.github.io/hidden-information-book/study05.html#theorem-15-2) | On paper | Necessity and sufficiency of all suffix rank bounds remain. |
| [15.3](https://localsymmetry.github.io/hidden-information-book/study05.html#theorem-15-3) | On paper | Prove the width, minimum energy and uniqueness of the optimal Gram matrix. |
| [15.4](https://localsymmetry.github.io/hidden-information-book/study06.html#theorem-15-4) | On paper | Both the dimension obstruction and an attaining projection remain. |
| [15.5](https://localsymmetry.github.io/hidden-information-book/study06.html#theorem-15-5) | On paper | The reduction to active axes and the loop argument remain. |
| [15.6](https://localsymmetry.github.io/hidden-information-book/study07.html#theorem-15-6) | On paper | The dimension count must include every allowed write. |
| [15.7](https://localsymmetry.github.io/hidden-information-book/study07.html#theorem-15-7) | Partly verified | [Down-set bound](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Width.lean) checks the finite cover count and balanced sizes. The reduction from writes and equality cases remain. |
| [15.8](https://localsymmetry.github.io/hidden-information-book/study07.html#theorem-15-8) | On paper | The finite tests of parity gain leave the general optimum open to formalization. |

### Noise and shared computation

| Result | Lean status | Scope of the check |
|---|---|---|
| [15.9](https://localsymmetry.github.io/hidden-information-book/study08.html#theorem-15-9) | On paper | The stack requires a sharp bound with a common set of coordinates. |
| [15.10](https://localsymmetry.github.io/hidden-information-book/study08.html#theorem-15-10) | On paper | The collision condition needs both directions for all admissible changes. |
| [15.11](https://localsymmetry.github.io/hidden-information-book/study08.html#theorem-15-11) | On paper | Compare all tree shapes and treat the transition value. |
| [15.12](https://localsymmetry.github.io/hidden-information-book/study08.html#theorem-15-12) | On paper | The sibling criterion concerns exact computation and random perturbations together. |
| [15.13](https://localsymmetry.github.io/hidden-information-book/study08.html#theorem-15-13) | On paper | The shared-key optimum requires the product grid and common contrast probabilities. |
| [15.14](https://localsymmetry.github.io/hidden-information-book/study09.html#theorem-15-14) | On paper | The finite example does not establish the continuous open-image step. |
| [15.15](https://localsymmetry.github.io/hidden-information-book/study09.html#theorem-15-15) | On paper | The onto argument and both sharp constants remain. |

### Addresses and approximation

| Result | Lean status | Scope of the check |
|---|---|---|
| [15.16](https://localsymmetry.github.io/hidden-information-book/study10.html#theorem-15-16) | On paper | The softmax ratio bound must allow weights that depend on contents. |
| [15.17](https://localsymmetry.github.io/hidden-information-book/study10.html#theorem-15-17) | Partly verified | [Star](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Star.lean) checks the graph count. Deriving graph hypotheses from continuous, adaptive reads remains. |
| [15.18](https://localsymmetry.github.io/hidden-information-book/study10.html#theorem-15-18) | Partly verified | [Forest](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Star.lean) checks the graph implication for exact reads. The topology, approximate construction and gain bound remain. |
| [15.19](https://localsymmetry.github.io/hidden-information-book/study10.html#theorem-15-19) | On paper | Prove surjectivity for finite uniform error and the exact homeomorphism separately. |
| [16.1](https://localsymmetry.github.io/hidden-information-book/ch16.html#theorem-16-1) | Partly verified | [Nearest sets](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Rounding.lean) proves both directions for a transported cost, including ties. Check its identification with the printed quadratic form. |
| [17.1](https://localsymmetry.github.io/hidden-information-book/ch17.html#theorem-17-1) | On paper | The weighted loss inequality and the unique allocation both remain. |
| [17.2](https://localsymmetry.github.io/hidden-information-book/ch17.html#theorem-17-2) | On paper | Prove the optimal tie and the choice of competitor. |
| [17.3](https://localsymmetry.github.io/hidden-information-book/ch17.html#theorem-17-3) | Partly verified | [Allocation regret](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) checks the bound on one feasible set using pointwise uniform error. Awaiting statement review. |

### Repeated computation

| Result | Lean status | Scope of the check |
|---|---|---|
| [18.1](https://localsymmetry.github.io/hidden-information-book/study11.html#theorem-18-1) | On paper | The [17-weight example](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/chapter18/Collision.lean) is a separate result. The projection formula and positivity test remain. |
| [18.2](https://localsymmetry.github.io/hidden-information-book/ch18.html#theorem-18-2) | Partly verified | [Stopping rule](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) checks the finite crossing, earliest minimum, tie and zero-drift limit from the risk formula. Derive that formula from the probability assumptions. |
| [18.3](https://localsymmetry.github.io/hidden-information-book/study11.html#theorem-18-3) | On paper | Applying the two-group PCA result requires the normalized reader losses. |
| [18.4](https://localsymmetry.github.io/hidden-information-book/study11.html#theorem-18-4) | On paper | Prove reach, both angular constraints and the feasibility criterion. |
| [18.5](https://localsymmetry.github.io/hidden-information-book/study13.html#theorem-18-5) | On paper | The shared key, view weights and common decision rule all matter. |
| [18.6](https://localsymmetry.github.io/hidden-information-book/study14.html#theorem-18-6) | On paper | Endpoint checks do not establish the curvature inequality over an interval. |
| [18.7](https://localsymmetry.github.io/hidden-information-book/study14.html#theorem-18-7) | On paper | Prove the multiclass bound, including the worst competing answer. |

### Cache limits

| Result | Lean status | Scope of the check |
|---|---|---|
| [19.1](https://localsymmetry.github.io/hidden-information-book/ch19.html#theorem-19-1) | On paper | Equality on an open slice requires independence of the projected exponentials. |
| [21.1](https://localsymmetry.github.io/hidden-information-book/ch21.html#theorem-21-1) | Partly verified | [Calibration](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/ActivationStructure.lean) proves the two-point inequality. [Response gap](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/ResponseGap.lean) checks the lower bound and swap in the worked example, given the weights. Cover size, message count and rank remain. |
