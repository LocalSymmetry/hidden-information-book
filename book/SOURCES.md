# Sources & Contributions

*Hidden Information · LocalSymmetry / Gnomon Research Series · December 2026*

Who established the result, what did we do with it, and how much can we claim? Each chapter links a claim to its antecedents, identifies our work and separates project records from independent sources. Follow a chapter title below for the references and the precise scope of each source.

## Books to read alongside this one

In [Chapter 1](https://localsymmetry.github.io/hidden-information-book/ch01.html#fibers-and-determinacy) one extra bit settles the bank’s decision. The auditor needs ten bits for the exact amount. Where you go next depends on which part of that problem interests you.

- **Which details can I drop?** Bsmpx’s *[What Information Can Be Discarded?](https://zenodo.org/records/23943457)* asks which states a system can treat alike while preserving specified outcomes. Compare the database experiment in Table 36 with the synthetic attention experiment in Table 6. The companion *[What Information Must Be Kept?](https://zenodo.org/records/23933793)* asks how much extra information lets you recover the original state. Equations (8) and (9) explain why the largest fiber matters.
- **What error is unavoidable?** Traub, Wasilkowski and Woźniakowski’s *[Information-Based Complexity](https://books.google.com/books/about/Information_based_complexity.html?id=Fx1PAQAAIAAJ)* studies the answers consistent with a measurement. Try [§3 of the shorter survey](https://arxiv.org/html/math/9201269v1#C0.Sx3) after Theorem 1.1. Our pair of accounts gives a lower bound. Their radius of information asks how well a single answer can serve the entire set.
- **How do I measure what a summary keeps?** Start with the examples of coding and inference in MacKay’s *[Information Theory, Inference, and Learning Algorithms](https://www.inference.org.uk/mackay/itila/toc.html)*. For statistical sufficiency and data processing, turn to §3.5 of Polyanskiy and Wu’s *[Information Theory: From Coding to Learning](https://doi.org/10.1017/9781108966351)*.
- **Why do some neurons give identical readings?** Chapters 3 and 4 of Pinkus’s *[Ridge Functions](https://doi.org/10.1017/CBO9781316408124)* treat uniqueness and identification. In [Figure 8.3](https://localsymmetry.github.io/hidden-information-book/ch08.html#fig-activation_atlas), try to tell two rows apart. Then read Theorem 8.1 with the weight as the variable and each input as a direction.
- **How can compression teach a network what to represent?** Buchanan, Pai, Wang and Ma’s *[Principles and Practice of Deep Representation Learning](https://arxiv.org/abs/2606.06624)* builds from [compression of a distribution](https://ma-lab-berkeley.github.io/deep-representation-learning-book/Ch4.html) to [Transformer architectures](https://ma-lab-berkeley.github.io/deep-representation-learning-book/Ch5.html). Compare their learning objective with the question we ask in Chapter 12 about the time it takes to learn one component of a target.
- **Which inputs influence a prediction?** Molnar’s *[Interpretable Machine Learning](https://christophm.github.io/interpretable-ml-book/)* explains how to choose and interpret feature importance measures. Compare permuting a feature with the Chapter 14 experiment that transfers a recorded signal from one prompt to another.
- **What will the change cost in production?** Reddi’s *[Machine Learning Systems](https://mlsysbook.ai/)* follows the costs from [data engineering](https://mlsysbook.ai/vol1/04_data_engineering/04_data_engineering.html) through [quantization](https://mlsysbook.ai/vol1/10_model_compression/10_model_compression.html#sec-model-compression-precision-reduction-strategies-db83). Read the [Volume II preview on KV caches](https://mlsysbook.ai/vol2/10_inference/10_inference.html#sec-inference-scale-kv-cache-compression-943a) alongside [the four corners in Chapter 19](https://localsymmetry.github.io/hidden-information-book/ch19.html#which-two-slots-would-you-keep).

## Where the distinction matters most

Our contribution begins with a way to carry a test from one field into another. Pick two cases that need different answers. Follow them until the system loses the distinction. Then try the smallest repair you can justify.

In [Figure 8.3](https://localsymmetry.github.io/hidden-information-book/ch08.html#fig-activation_atlas) twelve rows give nine different answer patterns. Four of the five tests suffice to tell all nine patterns apart. Three binary tests can separate at most eight patterns. In [Figure 19.3](https://localsymmetry.github.io/hidden-information-book/ch19.html#fig-cache_corners) two slots preserve the slope of an answer at the origin. A third is needed to preserve the curvature of the log mass as well. Both counts depend on the question.

- **Measurement budgets.** [Chapter 6](https://localsymmetry.github.io/hidden-information-book/ch06.html#sources-and-contributions-for-chapter-6) gives the Gaussian family result with its positive-cut condition and an example where charging an empty private dimension overprices the bank. The structured moment threshold comes from Gnomon working notes. The chapter now includes the volume and projection argument, the partition proof and the reduction to a fixed target. Independent review of the result and its priority remains open.
- **Neural activations.** [Chapter 8](https://localsymmetry.github.io/hidden-information-book/ch08.html#sources-and-contributions-for-chapter-8) credits ridge uniqueness to Buhmann and Pinkus. Theorem 8.2 addresses a different issue. Can a single identity between dilations force a profile with a full one-sided expansion to be polynomial even away from zero? [Chapter 10](https://localsymmetry.github.io/hidden-information-book/ch10.html#sources-and-contributions-for-chapter-10) gives a second concrete calculation comparing a continuum of probes with a grid.
- **Rank and order.** [Chapter 14](https://localsymmetry.github.io/hidden-information-book/ch14.html#sources-and-contributions-for-chapter-14) starts from established pooling and connected-design arguments. Our derivations address prescribed rank losses in disjoint groups and give a sharp contrast error of $4h(k-h)\varepsilon/k$ for two cyclic orders. Binary swap cancellation and the one-rival forward KL calculation have direct precedents.
- **Two readers.** The trace optimum in [Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#sources-and-contributions-for-chapter-15) recovers the binary state-discrimination dual. Two-reader fair PCA in [Chapter 18](https://localsymmetry.github.io/hidden-information-book/ch18.html#sources-and-contributions-for-chapter-18) also has a published solution. Our focus is the construction of feature banks and the joint feasibility test with width, gain, energy and error constraints.
- **Attention.** [Chapter 19](https://localsymmetry.github.io/hidden-information-book/ch19.html#sources-and-contributions-for-chapter-19) credits MoMA for the anchored simplex. To match a full first-order response with unrestricted slots and positive anchor masses, we count the rank of the cross-covariance. This objective leaves the key covariance free. [Chapter 20](https://localsymmetry.github.io/hidden-information-book/ch20.html#sources-and-contributions-for-chapter-20) records how the calibration choices performed on the stated samples.

These are statements of contribution. Priority for the narrower mathematical formulations remains open. A project’s own preprint documents provenance, and an independent result may use different notation or appear in another field.

## Chapter guide

### I · Data models

#### [1. Where Information First Disappears](https://localsymmetry.github.io/hidden-information-book/ch01.html#sources-and-contributions-for-chapter-1)

The chapter turns view determinacy into a debugging procedure. It traces conflicting customer summaries back to a specific rollup and demonstrates a one-column repair on the two histories.

**Assessment.** Established quotient and minimax facts. Theorem 1.2 follows by monotonicity of the prefix equivalence relations. The earliest use of the diagnostic name outside the project remains unverified.

#### [2. When Tables Lie Without Containing a Single Wrong Number](https://localsymmetry.github.io/hidden-information-book/ch02.html#sources-and-contributions-for-chapter-2)

The chapter connects a target query’s interaction matrix to a warehouse design choice. With unrestricted real variation and fixed rank-one measurements, the centered rank counts how many extra sums must survive the rollup. The cycle witness and NumPy example make that count testable.

**Assessment.** Application of established contingency-table moves, two-way interaction decomposition and matrix rank. The specific database formulation is already in the project notes. Priority for this measurement interpretation remains open.

#### [3. Why Timing Is Information](https://localsymmetry.github.io/hidden-information-book/ch03.html#sources-and-contributions-for-chapter-3)

The chapter pairs a one-pass order statistic with a test for information erased by pooling. It reports the project’s particular length-shift and classification experiments and gives a worked example in which a positively correlated feature raises deployed squared error.

**Assessment.** Established Gaussian projection, signature coordinates and squared-loss algebra. The two-inclusion diagnostic is a project formulation of invariance and recoverability. The experiments establish observations for the recorded runs. General superiority and priority for this combination remain unresolved.

### II · Reliable information

#### [4. Bits, Surprise, and Invisible Interactions](https://localsymmetry.github.io/hidden-information-book/ch04.html#sources-and-contributions-for-chapter-4)

The chapter tests two ways of measuring what a missing sensor costs on the same three states. Its four-source audit and the worked parity table give readers separate checks for lost information and interactions missed by linear screening.

**Assessment.** Classical entropy and Fourier identities, with a project-specific numerical audit. The three-state construction is an elementary counterexample. Its first appearance has not been established.

#### [5. Can You Trust Your Measurements?](https://localsymmetry.github.io/hidden-information-book/ch05.html#sources-and-contributions-for-chapter-5)

The chapter translates function correction into a test for a sensor bank and pairs it with a check of how many records all sensors accept together. The project contributes the signed-query implementation and the worked tests for the short and doubled banks.

**Assessment.** Established distance, intersection and derivative results, adapted here to measurement design. The signed-query mapping has a project record. The audit does not establish priority for that mapping or optimality for the doubled code.

#### [6. Why Some Recoverable Answers Are Practically Unrecoverable](https://localsymmetry.github.io/hidden-information-book/ch06.html#sources-and-contributions-for-chapter-6)

The chapter connects a target-specific recovery bound to sensor allocation after erasures. Gnomon working notes state the Gaussian moment thresholds for overlapping families and individual targets. The chapter derives them for independent Gaussian rows with full support in each family’s subspace. The paired bank experiment and the orthogonal helper calculation illustrate how an extra row can stabilize a particular answer.

**Assessment.** Classical optimal recovery, Wishart theory and partition truncation support the derivation. The overlapping-family moment threshold and the target-specific exponent are identifiable project results. The written proofs in Chapter 6 have no corresponding Lean check in the cited files. Independent priority remains open.

### III · Activation geometry

#### [7. ReLU, Sigmoid, and the Shapes They Can Detect](https://localsymmetry.github.io/hidden-information-book/ch07.html#sources-and-contributions-for-chapter-7)

We put these restrictions in the same signed-mass test. The ring and the balanced ray let a reader check separately which antipodal sums, differences and radial moments a neuron can see.

**Assessment.** Synthesis and worked examples. Prior identifiability and expressivity results already give the core tanh and ReLU restrictions.

#### [8. A General Theory of What an Activation Can See](https://localsymmetry.github.io/hidden-information-book/ch08.html#sources-and-contributions-for-chapter-8)

We organize the finite-set kernel by parity, radius and the tensor moments that can cancel across lines. Theorem 8.2 gives a useful further test. One nontrivial relation among positive dilates modulo polynomials forces a continuous profile with a full integer-power expansion at zero to be polynomial everywhere on the half-line.

**Assessment.** Theorem 8.1 combines established ridge-function uniqueness with finite-dimensional bookkeeping. The one-sided asymptotic hypothesis and global conclusion of Theorem 8.2 are a candidate contribution. Priority in the wider literature on dilation equations remains open.

#### [9. What Biases and Gates Change](https://localsymmetry.github.io/hidden-information-book/ch09.html#sources-and-contributions-for-chapter-9)

We use signed masses to compare a fixed shift with variable bias and a fixed gate with an entire family of linear gates. Pairing a first-layer feature with its reflected feature also gives a short separation proof for two bias-free SiLU or GELU layers.

**Assessment.** The variable-bias result, affine lifting, GLU architectures and ReLU homogeneity have clear precedents. The paired-feature construction and gate bookkeeping are useful finite-set deductions. Priority for those particular deductions remains unverified.

#### [10. Why a Tiny Direction Can Dominate a Network](https://localsymmetry.github.io/hidden-information-book/ch10.html#sources-and-contributions-for-chapter-10)

We compare the same probes on three-point targets and a symmetric outlier mixture, then contrast continuous weights with a finite grid in a seven-point ReLU example. These calculations distinguish a weak but visible contrast from a contrast lost by discretization.

**Assessment.** The Gram operator, correlation identities and normalization derivatives are established tools. The seven-point conditioning and grid comparison is a candidate worked result under the specified weight laws. Its priority is unresolved.

#### [11. Curvature, Frequencies, and Hidden Interactions](https://localsymmetry.github.io/hidden-information-book/ch11.html#sources-and-contributions-for-chapter-11)

We use the hinge, Hermite and Walsh representations to ask which contrast a probe can detect. In the eight-row example, multiplying by a known parent variable changes the leading power of the raw parity coefficient from cubic for tanh to quadratic for the specified gated probe.

**Assessment.** The three representations and the ReLU decay rate are established. The direct calculations for the chosen gate and the sigmoid proof are useful derivations. They do not establish priority or a training-rate advantage.

### IV · Neural learning

#### [12. What Neural Networks Learn First](https://localsymmetry.github.io/hidden-information-book/ch12.html#sources-and-contributions-for-chapter-12)

The chapter computes the Gaussian H₃ correlation of one SwiGLU unit, including the cross-overlap term. It uses the resulting curvature to predict a local escape time and compares it with the reported PARITY-DYN-02 runs.

**Assessment.** A worked specialization of Hermite integration by parts and earlier leap analyses. The explicit partial-parent formula merits attribution to this derivation. Establishing priority would require a wider search of gated single-index models.

#### [13. When Learning One Pattern Prevents Learning Another](https://localsymmetry.github.io/hidden-information-book/ch13.html#sources-and-contributions-for-chapter-13)

The chapter evaluates a weak quadratic mode at the strong mode’s halfway point and compares the equilibria under decay and a scaled Gram penalty. It also derives a normalized shortcut coefficient for a two-feature model and reports how a changed hop count exposed a flaw in the register generator.

**Assessment.** The matrix equation, soft orthogonality and environment gradient alignment have explicit precedents. The half-time comparison and scalar normalization are useful derivations. Priority for the exact normalization and replication of the pilot remain open.

#### [14. How to Know Whether a Hidden Signal Is Real](https://localsymmetry.github.io/hidden-information-book/ch14.html#sources-and-contributions-for-chapter-14)

Theorem 14.1 combines rival selection, separate arithmetic and geometric pools, global normalization and a correction for fixed group masses. Theorem 14.2 gives a two-pass reconstruction for a single cycle and the sharp error for each specified contrast, followed by a binary reward calculation. The book also contributes the four-gate workflow, the swapped-rate example and the digit and ink experiments, including failed predictions. Theorem 14.3 gives a sharp bound for a finite message. Our decoder experiment tests whether the predicted message actually transfers between prompts. The two-box experiment tests every subset of seven positions under two donor rules. Its exact choice description is confined to those grids. Theorem 14.4 derives a shared codebook from overlapping pairs at a tight alphabet size. The switchboard, partner transfer bound and twin circuits are exact constructions. Our [Qwen comparison](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/community) adapts the neuron community tests of Shilov and colleagues. We contribute the controlled transfer task, two ways to reselect members, and a comparison on the same eligible tests. Neither refinement established a reliable advantage. Priority for the quantitative statements is open.

**Assessment.** Established methods underlie both results. The grouped two-direction formula in RANK.1 and the sharp pairwise coefficient in ORDER.1 are concrete derivations to credit here. The searches did not settle priority for either formula. Binary swap cancellation is already published.

### V · Hidden symmetries

#### [15. Different Parameters, the Same Computation](https://localsymmetry.github.io/hidden-information-book/ch15.html#sources-and-contributions-for-chapter-15)

The chapter translates balancing into a test for choosing coordinates at a transformer bridge. It pairs a placement rule for nested feature spaces with a minimum-energy construction for two readers, then shows how to lift the solution back to constrained raw features. The handwriting example reports when the tighter gain bound buys no additional certified decisions. Theorem 15.4 computes the minimum dimension of the error span for a fixed linear edit. The supporting notes derive the tree block test and integer width example. Theorems 15.5 and 15.6 give an exterior test on loops and a width separation for a normalized readout under repeated writes. Theorem 15.7 specializes set generation to write-invariant codes. Theorem 15.8 credits the head count to Rajaraman, Sundaram and Tesfaye. Our further calculations concern the extremal coefficient, gain, optimal settings and routed error budgets. Theorems 15.9 and 15.10 apply classical estimation and reachability to the compatibility of readers across layers and the order of residual updates. Theorems 15.11–15.13 concern optimal wiring, a local test for unwanted responses and the cost of sharing keys under explicitly stated noise models. The companion gives proofs and synthetic checks. Theorems 15.14–15.16 concern the necessity of a shared identity function, an additive update in a tied register and the minimax error of bounded attention mixtures. Their proofs use explicit resource assumptions. Theorems 15.17–15.19 derive the common cell, the accuracy cost of avoiding it and a repeated update from observation budgets. The formal checks cover future equivalence, distinguishing words, the combinatorial covering bound and the finite star count after the topological step. Priority for the specific formulations is unsettled.

**Assessment.** The balancing, equalization, rank approximation, matching and binary trace formulas have established antecedents. The particular combination of placement, gain and raw-feature constraints is an application. Priority for that combination remains open.

#### [16. Quantization Is a Discrete Decision Problem](https://localsymmetry.github.io/hidden-information-book/ch16.html#sources-and-contributions-for-chapter-16)

The chapter uses a codebook transport test to diagnose why an exact real change of coordinates can alter discrete rounding. It connects the project’s two-sided residual calculation and allocation reversal to concrete tests of the encoder and file format.

**Assessment.** Theorem 16.1 is a change-of-variables argument. Related rounding and triangular decompositions are established. The particular numerical comparisons belong to the project. The evidence does not establish priority for two-sided GPTQ or isolate the effect of rotation in the native files.

#### [17. The Token That Was Almost Invisible](https://localsymmetry.github.io/hidden-information-book/ch17.html#sources-and-contributions-for-chapter-17)

The project isolates a key-projection failure and tests a three-stratum, trace-normalized calibration rule with diagonal shrinkage. The chapter reports matched-byte comparisons alongside a decision guardrail that failed despite lower KL and a separate allocation experiment that regressed.

**Assessment.** Token weighting, sink-aware quantization, optimal proportional allocation, the binary KL boundary and uniform surrogate regret all have prior art. The specific calibration recipe, model comparisons and negative controls are the project’s work. The effect of each ingredient in isolation remains unresolved.

#### [18. When a Transformer Thinks Twice](https://localsymmetry.github.io/hidden-information-book/ch18.html#sources-and-contributions-for-chapter-18)

The two-reader width formula is an application of published fair PCA. The alternating-table example uses partial regression. We work out a stopping rule for a particular drift cost and convert two readers' gain and energy limits into angular tolerances. For the four-pass experiment, we keep one answer key across runs, test whether the last write can be replaced by a mixture and calculate how much answer mass a new choice needs.

**Assessment.** We credit the [published two-group optimization](https://papers.nips.cc/paper_files/paper/2019/file/2201611d7a08ffda97e3e8c6b667a1bc-Paper.pdf#page=3) in 18.3 and the [known two-signal geometry](https://arxiv.org/pdf/2405.07281v2#page=3) in 18.4. The last three arguments use [logistic loss factorization](https://proceedings.mlr.press/v48/patrini16.pdf#page=3), [perspective](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf#page=103), [logarithmic pooling](https://arxiv.org/pdf/1202.3710v1#page=5) and [interval dominance](https://arxiv.org/pdf/1807.01846v3#page=5). The [seven comparisons](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/chapter18) trace the reductions and the dated examples. We leave priority for the particular formulations open. The [Ouro record](https://github.com/LocalSymmetry/gnomon-public/tree/main/results/loop-composition) checks the last write on stored inputs. The clean average won the eight-view test.

### VI · KV-cache reduction

#### [19. Attention Is a Reverse Measurement System](https://localsymmetry.github.io/hidden-information-book/ch19.html#sources-and-contributions-for-chapter-19)

The chapter characterizes equality by projected sums of key pairs and separates two matching targets. The Gnomon analysis gives the minimum slot count for the complete first-order response via cross-covariance rank, then fits curvature within a rank-one factorization.

**Assessment.** A mathematical specialization and a measured routing rule. Moment summaries, the simplex slots, anchor biases and the projected-Jacobian construction already appear in prior work. Priority for the exact projected-sum formulation or its cross-rank specialization remains unresolved.

#### [20. What a Transformer Actually Needs to Remember](https://localsymmetry.github.io/hidden-information-book/ch20.html#sources-and-contributions-for-chapter-20)

Gnomon uses retained masses and values as the center for two calibration fits, then tests a coupled per-query-head bias estimate with deletion-based selection and frozen values. The book connects these specific choices to a projection identity and records where a simple selector is competitive.

**Assessment.** A documented implementation and empirical comparison. Prior-centered ridge, least-squares attention matching, partial pooling and asymmetric KV compression all have precedents. The combination’s priority and its performance outside the reused panels remain open.

#### [21. The Limit: What No Compression Method Can Remove](https://localsymmetry.github.io/hidden-information-book/ch21.html#sources-and-contributions-for-chapter-21)

The chapter puts the response-covering, bit-counting and rank tests side by side, with an explicit softmax spectrum for orthonormal values. It pairs these tests with a reproducible 120-to-4 example and a byte ledger for hypothetical hybrid caches. The grouping calculation gives a softmax construction that attains the row bound on the specified finite queries with unrestricted virtual keys and values.

**Assessment.** A worked synthesis of classical bounds and earlier attention-space results. The proposed needle-plus-rank budget is a testable design hypothesis. Its accuracy and storage cost across natural workloads remain unresolved.

## Method and limits

Six reviews, all by the person described in [Who made this book](https://localsymmetry.github.io/hidden-information-book/index.html#who-made-this-book), covered the 21 chapters and six exercise sets in [the starting edition](https://github.com/LocalSymmetry/hidden-information-book/tree/870efa9c80b694ef38335d9cb574a9194f291002). We searched for the underlying mathematical statements, special cases and neighboring methods, then compared the hypotheses and outputs with the chapter claims. We checked the [companion archive](https://github.com/LocalSymmetry/gnomon-public/tree/fa26a770c4b25761c561d2c8bf87c1fa0592734d) separately for project records. Where only bibliographic records or abstracts were available, the comparison is limited to the information they support.

The guide reports a targeted literature review. It cannot establish worldwide priority. The worked examples, laboratory scripts and model runs are different forms of evidence. The numerical checks cover selected examples. The review did not retrain the language models or independently reconstruct every historical run. [Appendix E](https://localsymmetry.github.io/hidden-information-book/appendix.html#appendix-e-what-the-lean-files-establish) maps the available formal evidence.

## Citing this edition

LocalSymmetry / Gnomon Research Series (2026). *Hidden Information: What Data, Neural Networks, and Transformers Can and Cannot See*. Second edition, chapter and result number. Include the [revision](https://github.com/LocalSymmetry/hidden-information-book/commits/main/) you used. For a result credited to earlier authors, cite their paper directly. Cite this book for its derivation, example, implementation or measured comparison when you use it.
