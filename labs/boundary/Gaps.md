# A research map for neural interpretability

20 December 2026 · Gnomon · Working assessment, with a 90-day test plan

**The question.** What part of a computation can be moved, replaced, composed or compressed while preserving every distinction an observer is entitled to check? We want an explanation that predicts the result of a new intervention before seeing its output.

The programme has three levels. At a *finite boundary*, enumerate named settings, interventions, questions and scores. At a *structural boundary*, prove a factorization or a family of response identities. At a *neural boundary*, identify the specific computation that realizes those identities and test whether they generalize. An exact theorem at one level does not automatically transfer to another.

## Which limits survive nonlinear readout?

[Degree and storage](Depth.md) now give a classification for linear Boolean writes followed by polynomial readout. [One fixed-query layer](AttentionGain.md) has a sharp bound on the gain needed to represent parity. [Homogeneous positions](Tied.md) admit an explicit optimal choice of the attention weights and pay an exponential penalty in gain at unrestricted head count. [Routed composition](Gates.md) gives a bounded-error tree and a condition under which communication can fail at every depth.

Three next questions have different experimental requirements.

1. At a fixed intermediate number of heads, what gain can position-specific heads achieve? The endpoints of the count and gain optimizations alone do not give the full curve.
2. What replaces independent output errors if all heads are perturbed through one shared residual stream? A common direction need not realize the worst signs simultaneously.
3. Can a trained decoder recompute just the descendants of an edited fact? A mathematically legal routing graph need not occur in a trained model. Use protected facts and dependent answers as separate controls.

## Progress after the first map

The initial map below records what motivated the next set of tests. Four of its questions now have more precise answers.

- [Cycles](Rings.md). A pair of exposed legs at a time suffices for the finest common orthogonal split. The comparison graph can be a path. Raw single-bond actions can lose arbitrarily many blocks. Unrestricted network contraction cost remains.
- [Stability](Stability.md). A sweep using the gap and effective resistance controls mixed mass. Guaranteeing a balanced split requires additional information. Estimating the gap from noisy observations still needs error bars.
- [Repeated writes](Writes.md). The allowed actions classify exact feature spaces on a Boolean cube and give sharp width results for one normalized head. The tradeoff at intermediate very small tolerances remains open here.
- [Nonlinear composition](Attention.md). Two external tests at a fixed query recover the normalized answer and mass under the specified context access. Realizable contexts across decoder layers are a further question.

These results leave the neural architecture and replication tests open. The [Lean development](Future.lean) checks deterministic equivalence and finite witnesses only.

## A working contract

Specify the exposed ports, allowed interventions, external contexts, scored observations, error tolerance, coefficient domain and allowed changes of basis. Denote by $E_c(T)$ the observable consequence of placing the candidate piece $T$ in context $c$. For the finite linear case a piece used once gives a linear observable $E_c(T)=\langle C_c,T\rangle$ after fixing the surroundings and a scalar readout. Then

$$T\sim S\quad\Longleftrightarrow\quad T-S\in\operatorname{span}\{C_c\}^{\perp}.$$

A basis of the reachable tests suffices. If the test span is unknown, discovering it is part of the problem. If a shared component occurs $k$ times with linear contractions, use $T^{\otimes k}$ and the symmetric subspace for repeated copies. Mixed degrees up to $k$ fit after adjoining a constant. Arbitrary normalization, softmax and feedback do not give a bounded polynomial model for free.

**Why not a universal summary?** Suppose any product probe $x$ is allowed and we must predict even just the scalar singular value $|\langle T,\otimes_i x_i\rangle|$. Equality for $T,S$ implies $(p_T-p_S)(p_T+p_S)=0$ as a real polynomial identity. The polynomial ring has no zero divisors, so $T=\pm S$. Adding the option of a known constant reference removes the sign. No genuinely lossy invariant can be universally complete for all labelled surroundings. Low cost requires restrictions on contexts, structures or tolerances.

## Gap analysis

“Established” refers to a standard framework or result with sources linked in this directory. “Derived” means a proof is supplied here. These designations carry no historical priority claim. “Gap” states what this programme has yet to establish. A gap in this programme need not be open in the literature.

| Layer | What is available | What breaks | Decisive next check |
|---|---|---|---|
| Meaning and observations | The linear quotient above is exact for a component used once. | A few labels can miss distinctions a later reader uses. | Withhold a whole family of questions. Predict its response from the measured span or abstain. |
| Causal direction | Open tensors preserve boundary relations. Intervention surgery and causal abstraction give semantics. | Conditioning can use evidence from descendants. Editing a cause must fix its mechanism and recompute its descendants. | Compare actual recomputation, a cache patch and an observational conditional on the same cases. |
| Product structure | Rank-one cuts give a unique finest product partition. Rectangles suffice for additive separation on a full grid. | Equal low-order marginals miss parity. Zeros invalidate a log transform. | Enumerate a tiny grid, then compare the positive-table and signed criteria under controlled zeros. |
| Orthogonal blocks | Local orthogonality and the multilinear center are established. The tree transfer system below counts blocks from local equations. | Accidental null spaces, dead ports and arbitrary internal scalings can fool a numerical test. | Perturb and re-gauge every internal bond. Require predicted blocks to survive an explicit error ball. |
| Tree composition | A concise tree with at least three exterior ports admits a linear local test. Exact cut ranks are known. | A cyclic network may have a sufficient bond count and no compatible realization. | Characterize a single cycle with one chosen separator and measure extra dimensions after opening it. |
| Basis freedom | Gram comparisons solve one permitted orthogonal adapter. More general symmetries require mixed invariants. | Identical spectra can produce different responses to labelled controls. Separately valid adapters can be mutually inconsistent. | Require one adapter shared across all held-out contexts, including repeated and zero singular values. |
| Semantic edits | Theorem 15.4 gives the least error-span dimension, including a rank budget. The parallel sum measures the unconstrained scatter floor. | A dimension counts tiny and large errors equally. Highly oblique projectors amplify noise. | Solve the idempotent, bounded-gain, worst-case problem. Compare on a small grid with an exact lower bound. |
| Interaction order | Mixed differences, the Walsh transform and anchored expansions are exact on finite products. | A threshold can hide a large logit interaction or create a new discrete one. | Test choice, restricted probability, log odds and free text separately. Compare conclusions. |
| Stochastic messages | A square shared alphabet with majority success admits an exact missing-edge bound. | A spare symbol permits incompatible local codes even if all observed pairs succeed. | Estimate a lower bound on required message width using unseen combinations and known-noise controls. |
| Arithmetic | Smith invariants detect divisibility. A star of branches has three different minimum widths under three arithmetic assumptions. | Unbounded cancellation can fit a real approximation with fewer channels than any exact fit. | Restrict dynamic range and simulate representable coefficients with explicit clipping and rescaling. |
| Efficient tests | Structural rank and indecomposability have distinct determinant tests. Product probes and low-width contractions can be cheap. | A fixed-width chain already has hard crossing cuts. Exponentially small margins can defeat exact-arithmetic intuition. | Count actual model calls, bit cost and false negatives under noise. Compare with direct expansion wherever possible. |
| Native transformer | A frozen model can expose transferable facts and stale comparisons. The lab records all specified interventions. | One template, a short prefix, one checkpoint and restricted answers cannot establish a universal mechanism. | Hold out wording, tokenization, order, fact type, question family and a second model. Use adversarial donors. |
| Architecture | An explicit finite message makes a strong algebraic guarantee possible. | It can encode the answer by construction. Symbolic lookup already solves the original parsed task. | Remove supplied roles and span boundaries. Match parameters, training labels and inference cost. Include the simplest symbolic and recomputation baselines. |
| Independent replication | The exact examples are small and the recorded experiments can be rescored without a GPU. | Local replication is not independent evidence. | Obtain a separate reimplementation from the written protocol. Record discrepancies before any retuning. |

## The right computation for the question

| Question | Test | Scope and cost |
|---|---|---|
| Can this whole cut be reduced to one channel? | Pivot and two-by-two minors | Linear in explicit entries. Detect zero first. |
| Is there an independent orthogonal component on every port? | Nullity of the transfer equations, or one bordered determinant | Polynomial on explicit cores. Linear arithmetic in tree size with bounded local geometry by subspace passing. |
| How many answer directions will a linear replacement necessarily spoil? | Ranks of two change spaces and their combination | Exact on full data for unrestricted linear projections. For a reader, intersect **before** applying the reader. |
| How large is the shared obstruction under a sum-of-squares metric? | Parallel sum of the two weighted change Grams | One pseudoinverse. Excludes the idempotence constraint. |
| Can we find a nonsingular allowed matrix in a separable family? | A common moment curve | $nD+1$ probes suffice and are necessary for a fixed list under the stated promise. |
| Can we prove an arbitrary cut has rank at least $k$? | A determinant of product probes | $k^2$ calls to a true multilinear oracle. One-sided probabilistic failure bound. |
| Is one scalar determinant enough to reconstruct a mechanism? | No, even the whole determinant polynomial can coincide at different tensor ranks. | Keep response directions and verify gluing. |
| Can any fixed finite probes certify any unbounded network? | No. A ReLU tent can vanish on all tested points and peak elsewhere. | Add a function class, a cover and regularity, or a distributional claim. |

**A useful limitation on sampling.** In an $N$-coordinate tensor space let $p_1,\ldots,p_m$ be unit probes. Some coordinate unit tensor $E$ has $\sum_j|\langle p_j,E\rangle|^2\le m/N$ by summing over the basis. Yet $E$ itself is a product probe with response one. Thus a uniform multiplicative bound on the maximum response by $K$ times the largest fixed probe response needs at least $N/K^2$ probes even for rank-one tensors. This concerns a particular norm guarantee. It does not rule out exact recovery with high precision and stronger assumptions.

## Research order for the next 90 days

The targets below are proposed decisions, not experimental results. Publish every failure with its smallest reproducible witness. Start with CPU checks and saved responses. Additional paid computation is a separate decision.

| Window | Deliverable | What changes our mind |
|---|---|---|
| Days 1–14 | Independent proof audit and a second implementation of the tree block test. Freeze native tasks, model identities and scoring before fitting. | A single exact mismatch with dense expansion challenges the implementation or theorem. Identify the failed assumption. |
| Days 15–30 | A set of editing tasks with two independent facts, a comparison, a novel downstream rule and a protected unrelated question. Include disagreement between donors. | If a method passes only matched donors, reject the independent-edit claim. If clean performance is poor, change the diagnostic task before claiming a mechanism. |
| Days 31–50 | Analyze one loop and a conditioning bound. Build a routine that returns a certificate, a counterexample or “insufficient precision.” | A near-zero singular value alone earns no mechanism claim. Check gauge rescaling and a known perturbation budget. |
| Days 51–70 | Test a decoder with separate fact storage and explicit recomputation of derived relationships. Compare with full recomputation and a small learned alternative. | No architecture claim unless held-out recombination improves at matched cost without sacrificing the protected answers. |
| Days 71–90 | Release an independently runnable course unit, benchmark, negative controls, code and all claim-to-evidence links. | A reader must be able to reproduce the finite conclusions on an ordinary machine and identify exactly which conclusions still need a model. |

The best experiment to run next is to change a fact while withholding **the question that will be asked about it**. An explanation that truly transfers a fact should support a new operation on that fact. An explanation that transfers a cached answer can score perfectly on a fixed question and fail the moment the question changes.

## Reading paths

- [Structure, composition, gluing and stability](Structure.md)
- [Determinants, rank shortcuts, graph obstructions and stochastic transfer](Computations.md)
- [Arithmetic and width](Arithmetic.md)
- [Experiment and reproduction](README.md)

Primary frameworks include [normal factor graphs](https://arxiv.org/abs/1102.0316), [intervention surgery](https://arxiv.org/abs/1811.08338), [causal abstraction](https://arxiv.org/abs/2301.04709), [distributed alignment](https://proceedings.mlr.press/v236/geiger24a.html), [analytic finite witnesses](https://arxiv.org/abs/2306.06529) and [tensor complexity](https://arxiv.org/abs/0911.1393). The individual notes identify their closer precedents. This is a bounded research programme, not a universal classification of neural networks.
