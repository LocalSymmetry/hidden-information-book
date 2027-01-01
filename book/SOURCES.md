# Sources & Contributions

*Hidden Information · LocalSymmetry / Gnomon Research Series · December 2026*

Who established the result, what did we do with it, and how much can we claim? Each chapter links a claim to its antecedents, identifies our work and separates project records from independent sources. Follow a chapter title below for its sources. The [research companion](https://localsymmetry.github.io/hidden-information-book/companion.html) expands the proofs and controls from Chapters 6, 14, 15 and 18. The [comparison notes](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/attribution) link each result to the earlier text and to the checks you can run.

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

**Assessment.** Nash, Segoufin and Vianu give the determinacy condition in 1.1. The error bound follows from the triangle inequality. Theorem 1.2 uses the fact that a deterministic step cannot separate inputs already merged. The bank example shows how to find the responsible step and check a repair.

#### [2. When Tables Lie Without Containing a Single Wrong Number](https://localsymmetry.github.io/hidden-information-book/ch02.html#sources-and-contributions-for-chapter-2)

The chapter connects a target query’s interaction matrix to a warehouse design choice. With unrestricted real variation and fixed rank-one measurements, the centered rank counts how many extra sums must survive the rollup. The cycle witness and NumPy example make that count testable.

**Assessment.** The count argument uses classical moves for fixed margins. The real-table formula follows by centering the interaction and counting rank-one terms. The warehouse interpretation asks how many fixed extra sums to retain. The answer can drop for bounded integers, even with exactly the same margins.

#### [3. Why Timing Is Information](https://localsymmetry.github.io/hidden-information-book/ch03.html#sources-and-contributions-for-chapter-3)

The chapter pairs a one-pass order statistic with a test for information erased by pooling. It reports the project’s particular length-shift and classification experiments and gives a worked example in which a positively correlated feature raises deployed squared error.

**Assessment.** The Gaussian projection in 3.1 and the squared-loss identity in 3.2 are standard. The two inclusions let a practitioner test for leakage and lost distinctions separately. The classifier comparisons measure the entire edit on each test set. Inserting “please” also changes length and word counts.

### II · Reliable information

#### [4. Bits, Surprise, and Invisible Interactions](https://localsymmetry.github.io/hidden-information-book/ch04.html#sources-and-contributions-for-chapter-4)

The chapter tests two ways of measuring what a missing sensor costs on the same three states. Its four-source audit and the worked parity table give readers separate checks for lost information and interactions missed by linear screening.

**Assessment.** The switch calculation is Walsh expansion. Entropy submodularity explains the inequality for missing parts of a record. Two small examples show exactly where it breaks if we ask for a worst case or change the target. The four-bit study is a finite check.

#### [5. Can You Trust Your Measurements?](https://localsymmetry.github.io/hidden-information-book/ch05.html#sources-and-contributions-for-chapter-5)

The chapter translates function correction into a test for a sensor bank and pairs it with a check of how many records all sensors accept together. The project contributes the signed-query implementation and the worked tests for the short and doubled banks.

**Assessment.** Lenz and colleagues give the cross-target distance condition for substitution errors. Removing erased coordinates gives the mixed-error rule in 5.1. The two banks illustrate this calculation. The signed-query proof uses a different set of check labels, and doubling the short bank gives a sufficient length for two errors.

#### [6. Why Some Recoverable Answers Are Practically Unrecoverable](https://localsymmetry.github.io/hidden-information-book/ch06.html#sources-and-contributions-for-chapter-6)

The chapter connects a target-specific recovery bound to sensor allocation after erasures. Gnomon working notes state the Gaussian moment thresholds for overlapping families and individual targets. The chapter derives them for independent Gaussian rows with full support in each family’s subspace. The paired bank experiment and the orthogonal helper calculation illustrate how an extra row can stabilize a particular answer.

**Assessment.** Theorem 6.1 is an optimal recovery calculation. A standard inverse chi-square law gives the threshold for one unrestricted Gaussian family. The Gnomon argument for overlapping families uses only cuts of positive private dimension and recomputes the usable span for a fixed target after every erasure. Priority for that combination remains open.

### III · Activation geometry

#### [7. ReLU, Sigmoid, and the Shapes They Can Detect](https://localsymmetry.github.io/hidden-information-book/ch07.html#sources-and-contributions-for-chapter-7)

We put these restrictions in the same signed-mass test. The ring and the balanced ray let a reader check separately which antipodal sums, differences and radial moments a neuron can see.

**Assessment.** Reflection separates the linear and even parts of bias-free ReLU. The restriction was known. We put three signed point sets next to one another so that a reader can test a different failure on each.

#### [8. A General Theory of What an Activation Can See](https://localsymmetry.github.io/hidden-information-book/ch08.html#sources-and-contributions-for-chapter-8)

We organize the finite-set kernel by parity, radius and the tensor moments that can cancel across lines. Theorem 8.2 gives a useful further test. One nontrivial relation among positive dilates modulo polynomials forces a continuous profile with a full integer-power expansion at zero to be polynomial everywhere on the half-line.

**Assessment.** The degree bound in 8.1 comes from ridge-function uniqueness. The signed-mass formulation keeps the polynomial cancellations that survive across lines. For 8.2 the important case is a flat remainder. We located related independence results with other assumptions and leave priority for this exact formulation open.

#### [9. What Biases and Gates Change](https://localsymmetry.github.io/hidden-information-book/ch09.html#sources-and-contributions-for-chapter-9)

We use signed masses to compare a fixed shift with variable bias and a fixed gate with an entire family of linear gates. Pairing a first-layer feature with its reflected feature also gives a short separation proof for two bias-free SiLU or GELU layers. A comparison of two handwritten digits shows the restriction at work in trained networks.

**Assessment.** The variable-bias result belongs to classical approximation theory. Our finite tests distinguish one fixed shift from a variable shift, and one gate from a family of gates. We also give an explicit two-layer construction on finitely many rays. The linear limit for bias-free ReLU networks on symmetric data belongs to [Zhang, Saxe and Latham](https://arxiv.org/abs/2406.12615).

#### [10. Why a Weak Signal Is Easy to Miss](https://localsymmetry.github.io/hidden-information-book/ch10.html#sources-and-contributions-for-chapter-10)

We compare the same probes on three-point targets and a symmetric outlier mixture, then contrast continuous weights with a finite grid in a seven-point ReLU example. These calculations distinguish a weak but visible contrast from a contrast lost by discretization.

**Assessment.** The calculation separates existence of a useful weight from the chance of sampling it. The powers of the bias come from a particular seven-point design. The normalization example differentiates an existing architectural choice.

#### [11. Curvature, Frequencies, and Hidden Interactions](https://localsymmetry.github.io/hidden-information-book/ch11.html#sources-and-contributions-for-chapter-11)

We use the hinge, Hermite and Walsh representations to ask which contrast a probe can detect. In the eight-row example, multiplying by a known parent variable changes the leading power of the raw parity coefficient from cubic for tanh to quadratic for the specified gated probe.

**Assessment.** Peano’s kernel, the Hermite coefficients of ReLU and the Walsh derivative are earlier results. The Fourier calculation supplies a sign test for every odd sigmoid coefficient. The gate example compares two ways to measure the same three-way interaction.

### IV · Neural learning

#### [12. What Neural Networks Learn First](https://localsymmetry.github.io/hidden-information-book/ch12.html#sources-and-contributions-for-chapter-12)

The chapter computes the Gaussian H₃ correlation of one SwiGLU unit, including the cross-overlap term. It uses the resulting curvature to predict a local escape time and compares it with the reported PARITY-DYN-02 runs.

**Assessment.** The fixed-feature decay follows least-squares kernel flow. For a particular cubic target we work out the full correlation of one gated unit. That calculation predicts a crossing time under a specified initialization and loss. A finite training run tests the prediction.

#### [13. When Learning One Pattern Prevents Learning Another](https://localsymmetry.github.io/hidden-information-book/ch13.html#sources-and-contributions-for-chapter-13)

The chapter evaluates a weak quadratic mode at the strong mode’s halfway point and compares the equilibria under decay and a scaled Gram penalty. It also derives a normalized shortcut coefficient for a two-feature model and reports how a changed hop count exposed a flaw in the register generator.

**Assessment.** The factorization flow and its logistic solutions are prior work. Evaluating one feature when the other is halfway learned distinguishes delay from suppression. In a second example a variance penalty has an explicit effect that depends on how much the environments disagree.

#### [14. How to Know Whether a Hidden Signal Is Real](https://localsymmetry.github.io/hidden-information-book/ch14.html#sources-and-contributions-for-chapter-14)

Theorem 14.1 combines rival selection, separate arithmetic and geometric pools, global normalization and a correction for fixed group masses. Theorem 14.2 gives a two-pass reconstruction for a single cycle and the sharp error for each specified contrast, followed by a binary reward calculation. The book also contributes the four-gate workflow, the swapped-rate example and the digit and ink experiments, including failed predictions. Theorem 14.3 gives a sharp bound for a finite message. Our decoder experiment tests whether the predicted message actually transfers between prompts. The two-box experiment tests every subset of seven positions under two donor rules. Its exact choice description is confined to those grids. Theorem 14.4 derives a shared codebook from overlapping pairs at a tight alphabet size. The switchboard, partner transfer bound and twin circuits are exact constructions. Our [Qwen comparison](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/community) adapts the neuron community tests of Shilov and colleagues. We contribute the controlled transfer task, two ways to reselect members, and a comparison on the same eligible tests. Neither refinement established a reliable advantage. Priority for the quantitative statements is open.

**Assessment.** A connected design identifies the content differences in 14.2. We give the sharp error of the stated two-order calculation. The companion treats both KL directions in 14.1, the sharp row bound in 14.3 and the threshold for a shared code in 14.4. Earlier results cover several of the exact and single-rival cases.

### V · Hidden symmetries

#### [15. Different Parameters, the Same Computation](https://localsymmetry.github.io/hidden-information-book/ch15.html#sources-and-contributions-for-chapter-15)

The chapter translates balancing into a test for choosing coordinates at a transformer bridge. It pairs a placement rule for nested feature spaces with a minimum-energy construction for two readers, then shows how to lift the solution back to constrained raw features. The handwriting example reports when the tighter gain bound buys no additional certified decisions. Theorem 15.4 computes the minimum dimension of the error span for a fixed linear edit. The supporting notes derive the tree block test and integer width example. Theorems 15.5 and 15.6 give an exterior test on loops and a width separation for a normalized readout under repeated writes. Theorem 15.7 specializes set generation to write-invariant codes. Theorem 15.8 credits the head count to Rajaraman, Sundaram and Tesfaye. Our further calculations concern the extremal coefficient, gain, optimal settings and routed error budgets. Theorems 15.9 and 15.10 apply classical estimation and reachability to the compatibility of readers across layers and the order of residual updates. Theorems 15.11–15.13 concern optimal wiring, a local test for unwanted responses and the cost of sharing keys under explicitly stated noise models. The companion gives proofs and synthetic checks. Theorems 15.14–15.16 concern the necessity of a shared identity function, an additive update in a tied register and the minimax error of bounded attention mixtures. Their proofs use explicit resource assumptions. Theorems 15.17–15.19 derive the common cell, the accuracy cost of avoiding it and a repeated update from observation budgets. The formal checks cover future equivalence, distinguishing words, the combinatorial covering bound and the finite star count after the topological step. Priority for the specific formulations is unsettled.

**Assessment.** Classical balancing, factorization and rank approximation explain 15.1. The companion compares the restrictions imposed by edits, shared readers and repeated commands. We distinguish existing formulas from our reductions and test the sharp examples. In 15.8 the unconstrained head count belongs to earlier work.

#### [16. Quantization Is a Discrete Decision Problem](https://localsymmetry.github.io/hidden-information-book/ch16.html#sources-and-contributions-for-chapter-16)

The chapter uses a codebook transport test to diagnose why an exact real change of coordinates can alter discrete rounding. It connects the project’s two-sided residual calculation and allocation reversal to concrete tests of the encoder and file format.

**Assessment.** Transporting the nearest-codeword set is an elementary fact about a change of coordinates. Earlier methods already use rotations, compensation and two-sided curvature. Our examples expose failures when a tie rule, grid, bit budget or byte layout changes what the encoder can do.

#### [17. The Token That Was Almost Invisible](https://localsymmetry.github.io/hidden-information-book/ch17.html#sources-and-contributions-for-chapter-17)

The project isolates a key-projection failure and tests a three-stratum, trace-normalized calibration rule together with diagonal shrinkage and more damping. [Separate tests](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/evidence/2026-12-31-ch17-keys) show that the calibration rule brings nearly all of the improvement in token loss. They do not isolate position zero. The three weights were chosen by hand. The chapter reports matched-byte comparisons alongside a decision guardrail that failed despite lower KL. In a separate allocation experiment KL rose while perplexity fell.

**Assessment.** The allocation inequality is weighted Cauchy–Schwarz, the first tie is a known KL boundary, and the surrogate comparison is a standard uniform-error argument. Our contribution here is the calibration design and its paired evaluation, including the result that lost 18 correct answers on balance. The [saved results](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/README.md) hold the accuracies and the pass rule. We added the [sign tests and intervals](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/recount) afterward.

#### [18. When a Transformer Thinks Twice](https://localsymmetry.github.io/hidden-information-book/ch18.html#sources-and-contributions-for-chapter-18)

The two-reader width formula is an application of published fair PCA. The alternating-table example uses partial regression. We work out a stopping rule for a toy model with independent drift and convert two readers' gain and energy limits into angular tolerances. For the four-pass experiment, we keep one answer key across runs, test whether the last write can be replaced by a mixture and calculate how much answer mass a new choice needs.

**Assessment.** We credit the [published two-group optimization](https://papers.nips.cc/paper_files/paper/2019/file/2201611d7a08ffda97e3e8c6b667a1bc-Paper.pdf#page=3) in 18.3 and the [known two-signal geometry](https://arxiv.org/pdf/2405.07281v2#page=3) in 18.4. The last three arguments use [logistic loss factorization](https://proceedings.mlr.press/v48/patrini16.pdf#page=3), [perspective](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf#page=103), [logarithmic pooling](https://arxiv.org/pdf/1202.3710v1#page=5) and [interval dominance](https://arxiv.org/pdf/1807.01846v3#page=5). The [seven comparisons](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/chapter18) trace the reductions and the dated examples. We leave priority for the particular formulations open. The [Ouro record](https://github.com/LocalSymmetry/gnomon-public/tree/main/results/loop-composition) checks the last write on stored inputs. The clean average won the eight-view test. In the register test the control scored below guessing, so that comparison is no evidence for the recurrent path.

### VI · KV-cache reduction

#### [19. Attention Is a Reverse Measurement System](https://localsymmetry.github.io/hidden-information-book/ch19.html#sources-and-contributions-for-chapter-19)

The chapter characterizes equality by projected sums of key pairs and separates two matching targets. The Gnomon analysis gives the minimum slot count for the complete first-order response via cross-covariance rank, then fits curvature within a rank-one factorization.

**Assessment.** Cross-multiplication and independence of exponentials give the equality test in 19.1. Related work already treats exact fusion, appended slots, moment correction and simplex merging. We spell out which rank is necessary for the response alone and which rank is necessary when the key covariance must also match.

#### [20. What a Transformer Actually Needs to Remember](https://localsymmetry.github.io/hidden-information-book/ch20.html#sources-and-contributions-for-chapter-20)

Gnomon uses retained masses and values as the center for two calibration fits, then tests a coupled per-query-head bias estimate with deletion-based selection and frozen values. The book connects these specific choices to a projection identity and records where a simple selector is competitive. Our run of the published attention matching recipe failed on Pythia-160M, where keeping recent slots beat it by a factor of about eight million. We do not use it as a baseline. On QuALITY the intervals do not separate the combined method from TopK-RMS.

**Assessment.** Nonnegative least squares for masses and least squares for values were published before our calibration studies. We compare fits centered on the retained cache, share value rows across query heads and report the full-attention baseline. The choice of calibration queries changes which compressed method wins.

#### [21. The Limit: What No Compression Method Can Remove](https://localsymmetry.github.io/hidden-information-book/ch21.html#sources-and-contributions-for-chapter-21)

The chapter puts the response-covering, bit-counting and rank tests side by side, with an explicit softmax spectrum for orthonormal values. It pairs these tests with a reproducible 120-to-4 example and a byte ledger for hypothetical hybrid caches. The grouping calculation gives a softmax construction that attains the row bound on the specified finite queries with unrestricted virtual keys and values.

**Assessment.** Theorem 21.1 combines metric entropy, a finite packing, best rank approximation and a two-point minimax argument. In the independent-symbol example we can compute the exact minimum distance between two response tables by swapping their closest symbols. This calculation uses only the specified retrieval queries. The 85-fold figure is hypothetical byte accounting.

## Method and limits

Six reviews, all by the person described in [Who made this book](https://localsymmetry.github.io/hidden-information-book/index.html#who-made-this-book), covered the 21 chapters and six exercise sets in [the starting edition](https://github.com/LocalSymmetry/hidden-information-book/tree/870efa9c80b694ef38335d9cb574a9194f291002). We searched for the underlying mathematical statements, special cases and neighboring methods, then compared the hypotheses and outputs with the chapter claims. We checked the [companion archive](https://github.com/LocalSymmetry/gnomon-public/tree/fa26a770c4b25761c561d2c8bf87c1fa0592734d) separately for project records. Where only bibliographic records or abstracts were available, the comparison is limited to the information they support.

For this revision we compared all 45 numbered results, as well as the central examples in the eight chapters without a numbered theorem. Each number identifies a statement and its hypotheses. It carries no claim of priority. Dates on earlier drafts establish the history of this book. We cite papers separately for the mathematics. The [search log](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/search.csv) lists the queries and the number of records returned. [Chapter 18 has a separate log](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/chapter18/search.csv).

The guide reports a targeted literature review. It cannot establish worldwide priority. The worked examples, laboratory scripts and model runs are different forms of evidence. The numerical checks cover selected examples. The review did not retrain the language models or independently reconstruct every historical run. [Appendix E](https://localsymmetry.github.io/hidden-information-book/appendix.html#appendix-e-what-the-lean-files-establish) maps the available formal evidence.

## Citing this edition

LocalSymmetry / Gnomon Research Series (2026). *Hidden Information: What Data, Neural Networks, and Transformers Can and Cannot See*. Second edition, chapter and result number. Include the [revision](https://github.com/LocalSymmetry/hidden-information-book/commits/main/) you used. For a result credited to earlier authors, cite their paper directly. Cite this book for its derivation, example, implementation or measured comparison when you use it.
