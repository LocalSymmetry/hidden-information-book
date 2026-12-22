# Who proved what in Chapter 18?

[Read the chapter](https://localsymmetry.github.io/hidden-information-book/ch18.html) · [See the seven comparisons](https://localsymmetry.github.io/hidden-information-book/study14.html#sources-and-contributions-for-chapter-18) · [Run the checks](check.py) · [Inspect the search queries](search.csv)

*LocalSymmetry / Gnomon Research Series · 22 December 2026*

**The clearest published match is 18.3.** After normalizing the two data matrices, the problem is exactly two-group fair PCA. The projection identity in 18.1 is also standard. Our 17-weight example explains why that identity matters for a repeated block.

**The most specific analytical question is in 18.6.** Can the other tokens tell us whether mixing the two endpoint predictions will beat an intermediate write? We give a sufficient inequality in their logit derivatives, then check it on recorded inputs. The geometry behind it is classical. We found no earlier statement of that precise token test in the sources checked. Priority remains open for this and the other formulations.

For citation, attribute the examples, derivations in this setting and reported measurements to the project. Cite the underlying results separately. A date in the book history establishes when a statement appeared in this repository. It cannot establish who was first worldwide.

## 18.1 · Partial regression and an example with 17 weights

[Book statement](https://localsymmetry.github.io/hidden-information-book/study11.html#theorem-18-1) · [19 December version](https://github.com/LocalSymmetry/hidden-information-book/blob/54bb1f753eb3a3b0ec015d216dd7a50983e2b7fa/book/PART_5_HIDDEN_SYMMETRIES.md#L280-L282)

**Established.** [Frisch and Waugh](https://doi.org/10.2307/1907330) and [Lovell](https://doi.org/10.1080/01621459.1963.10480682) give the residualization principle. [Basu, pp. 5–9](https://arxiv.org/pdf/2307.00369v1#page=5) traces the earlier contribution of Yule and the scope of each version. With the indices fixed, write $Z$ for the tied design and $D$ for the extra columns. The larger column space is the orthogonal sum of the columns of $Z$ and those of $(I-P_Z)D$. By Pythagoras, the reduction in squared error is the squared norm of the projection of $(I-P_Z)y$ onto the latter space. This argument also works with redundant columns.

**Here.** For targets 0 and 1 sharing an index, a tied value costs at least $1/2$ in total squared error. Odd shares $3/4$ and $1/4$ let the two entries $-1/2$ and $3/2$ fit both targets. The other 15 integers use 15 indices. Swapping the tables changes the sign of the alternating term. The example and the swap calculation are separate from the measured comparison against a fitted tied table.

**What Lean checks.** The [19 December text](https://github.com/LocalSymmetry/hidden-information-book/blob/54bb1f753eb3a3b0ec015d216dd7a50983e2b7fa/book/PART_5_HIDDEN_SYMMETRIES.md#L282) marked this example as formalized. We could not locate the corresponding declaration in the public files. [Collision.lean](Collision.lean) is a fresh proof dated 22 December. Over an ordered field, `tied_lower` covers all assignments and all tied entries, `tied_attained` attains the lower bound, and `paired_cost` gives zero with the same indices. The proof covers the integer example. The general projection identity uses the argument above.

There are precedents for both parts of the design. [Liu et al., Figure 1](https://arxiv.org/pdf/2610.31309v1#page=3) share a token code across layer decoders. [Li](https://arxiv.org/abs/2609.30820) and [Zhao et al.](https://arxiv.org/abs/2610.16368) examine quantization under repeated use of weights. Our example concerns one weight index and pass-dependent table values.

## 18.2 · A stopping rule for a specified cost

[Book statement](https://localsymmetry.github.io/hidden-information-book/ch18.html#theorem-18-2) · [19 December version](https://github.com/LocalSymmetry/hidden-information-book/blob/54bb1f753eb3a3b0ec015d216dd7a50983e2b7fa/book/PART_5_HIDDEN_SYMMETRIES.md#L292-L294)

**Established.** [Lall, slides 19–20](https://web.stanford.edu/class/ee363/lectures/011_observ.pdf#page=19) gives the inverse Gram matrix for least-squares estimation of the initial state under white observation noise. Here the Gram matrix is diagonal with entries $S_T=\sum_{s=0}^{T-1}\rho^{2s}$ and $T$. [The covariance recurrence, slide 4](https://web.stanford.edu/class/ee363/lectures/021_kf.pdf#page=4) reduces to $v_{T+1}=\rho^2 v_T+\sigma^2$ for the scalar drift starting at zero.

**Here.** We charge the sum of the two estimation variances and the cost $v_T=\sigma^2S_T$ of a separate, compulsory update. The change in that sum is

$$
R_{T+1}-R_T=\rho^{2T}\left(\sigma^2-\frac{1}{S_TS_{T+1}}-\frac{1}{T(T+1)\rho^{2T}}\right).
$$

For $\rho>1$, the two subtracted terms decrease strictly to zero. Equality gives a tie between adjacent depths. The threshold depends on charging for the drift even when we ignore the new reading. The calculation supplies no optimal stopping rule for an arbitrary transformer.

**What Lean checks.** In [Practitioner.lean](../../formal/Practitioner.lean) use `r = ρ²` and `n = T − 1`. The proof of `Stopping.earliest` starts with the closed risk formula and proves the first crossing, the earliest minimum and the tie criterion. The observation and drift variances still need formal proofs. See the [statement review](../../formal/NEON.md).

## 18.3 · The published two-group fair PCA result

[Book statement](https://localsymmetry.github.io/hidden-information-book/study11.html#theorem-18-3) · [19 December version](https://github.com/LocalSymmetry/hidden-information-book/blob/09f57831f9b69af0c414ee5b9667ed632f550060/book/PART_5_HIDDEN_SYMMETRIES.md#L428-L445)

**Same optimization.** Take $B_i=T_i/\|T_i\|_F$ and $P=UU^\top$ with $U^\top U=I_k$. Then $1-e_i(P)=\|B_iU\|_F^2$. This is precisely the [FAIR-PCA objective on p. 2](https://papers.nips.cc/paper_files/paper/2019/file/2201611d7a08ffda97e3e8c6b667a1bc-Paper.pdf#page=2) of Tantipongpipat et al. Their [Theorems 1.1 and 1.2](https://papers.nips.cc/paper_files/paper/2019/file/2201611d7a08ffda97e3e8c6b667a1bc-Paper.pdf#page=3) establish the exact two-group optimization. A gap for three groups already appears in their [longer paper, Lemma 6.2](https://arxiv.org/pdf/1902.11281v3#page=20).

**Same spectral method.** [Shen, Davis, Lu and Bai](https://doi.org/10.1007/s10543-026-01109-9) use a different baseline for reconstruction loss. Compare [equations (3.6)–(3.7)](https://arxiv.org/pdf/2503.00299v1#page=5) with [equation (4.3)](https://arxiv.org/pdf/2503.00299v1#page=8). In the two-trace objective set $H_i=I/k-B_i^\top B_i$ for $k>0$. The sum of the $k$ smallest eigenvalues of the mixture of the $H_i$ is one minus the sum of the $k$ largest eigenvalues of the corresponding mixture of the $B_i^\top B_i$. The chapter gives its own short proof including endpoint weights. Equality of the two losses is unnecessary at a boundary optimum.

**Here.** We ask how many coordinates two readers can share, show why an arbitrary basis at a tied eigenvalue can fail, and illustrate the three-group gap with three lines at $0^\circ$, $60^\circ$ and $120^\circ$. We also report measurements on [fitted reader maps](../reader_geometry.json).

## 18.4 · Reader limits become signal thresholds

[Book statement](https://localsymmetry.github.io/hidden-information-book/study11.html#theorem-18-4) · [19 December version](https://github.com/LocalSymmetry/hidden-information-book/blob/f19bb8535d5aceeccb01f2e5eca30433ecf1f3cc/book/PART_5_HIDDEN_SYMMETRIES.md#L476-L504)

**Reduction.** For a storage direction $u$, let $c_i=|t_i u^\top|/\|t_i\|$ and $R_i=\ell_i\sqrt P/\|t_i\|$. Clipping the unconstrained scalar fit to $[0,R_i]$ gives relative squared error $1-c_i^2+\max(0,c_i-R_i)^2$. Solving for the smallest allowed $c_i$ gives the chapter's two branches for $q_i$. If $q_i>1$ even that reader alone fails.

**Established geometry.** After substituting real rows $h_i=t_i/(q_i\|t_i\|)$, the condition is

$$
\max_{\|u\|=1}\min_{i=1,2}|h_i u^\top|^2\ge1.
$$

This is the real two-receiver problem in [Cheng et al., equations (9)–(10)](https://arxiv.org/pdf/2405.07281v2#page=3) after fixing the channels and absorbing power and noise into the rows. With real rows the phase alignment in their solution reduces to a choice of signs. The [closed form in equation (22)](https://arxiv.org/pdf/2405.07281v2#page=4) gives an independent check. See also [G. Hu et al., §III](https://arxiv.org/pdf/2405.04120v1#page=2).

**Here.** The chapter starts with error allowances, gains and one storage budget. It derives the two required cosines and constructs the storage row. The [worked example](../one_channel.py) fails at energy $9/25$ and succeeds at $9/20$. The angle comparison itself follows from the triangle inequality and a shortest arc.

## 18.5 · One answer key across several runs

[Book statement](https://localsymmetry.github.io/hidden-information-book/study13.html#theorem-18-5) · [22 December version](https://github.com/LocalSymmetry/hidden-information-book/blob/0694d297710373ccfc9b44203aa4a220b46ce1f7/book/PART_5_HIDDEN_SYMMETRIES.md#L1667-L1691) · [Experiment](https://github.com/LocalSymmetry/gnomon-public/tree/5e85a2a1e1c80514ce16b60fd039b7a12d8816c6/results/loop-composition)

**Established.** [Patrini et al., Table 1 and Theorem 3](https://proceedings.mlr.press/v48/patrini16.pdf#page=3) give the linear odd part of logistic loss. The scalar identity $\ell(m,y)=\log(2\cosh(m/2))-ym/2$ applies to any final margin. Their learning result assumes a class of linear hypotheses. We use only the identity. [Loog, equations (9)–(10)](https://arxiv.org/pdf/1503.00269v2#page=10) compares two fits under a common unknown labeling. Maximizing a linear expression over independent signs is [duality between the infinity and one norms](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf#page=651).

**Here.** A permutation or reversal of a question determines the known sign of each view relative to a hidden answer. Keep one sign $\tau_g$ fixed per group over all runs. Summing changes first telescopes to the endpoint difference. With $d_{jg}$ the changes of the aligned group means, the unknown term is $-\sum_g\tau_g\sum_j d_{jg}/(2G)$. Thus the maximum adds $\sum_g|\sum_j d_{jg}|/(2G)$ to the known part. Full loss also charges for the change in $-\log M$.

If one group moves by $+1$ and then $-1$, its unknown contribution cancels exactly. Allowing the key to change between those runs invents a cost of $1/G$. Conversely, a dependency between groups can make independent maximization too pessimistic. The recorded 32-group comparison changes sign when we keep a fixed key. This numerical observation belongs to the project.

## 18.6 · Curvature from the outside logits

[Book statement](https://localsymmetry.github.io/hidden-information-book/study14.html#theorem-18-6) · [22 December version](https://github.com/LocalSymmetry/hidden-information-book/blob/0694d297710373ccfc9b44203aa4a220b46ce1f7/book/PART_5_HIDDEN_SYMMETRIES.md#L1741-L1762) · [Interval calculation](https://github.com/LocalSymmetry/gnomon-public/blob/5e85a2a1e1c80514ce16b60fd039b7a12d8816c6/results/loop-composition/code/chord.py)

**Established.** [Boyd and Vandenberghe, §2.3.3](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf#page=53) explain why a linear-fractional map sends line segments to line segments. Here $(P_A,P_B)$ goes to $(q,H)=(P_A/M,1/M)$ with $M=P_A+P_B>0$. [Section 3.2.6](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf#page=103) gives the perspective construction. For $x=P_A/P_B$ and $U(x)=1/P_B$ it gives $H(q)=(1-q)U(q/(1-q))$.

**Here.** On a fixed input suppose the logits are twice continuously differentiable in write strength and $m=\log x$ has nonzero derivative throughout. With $r_j=z_j-(z_A+z_B)/2$, the proof in the chapter and the [calculation in the research note](https://github.com/LocalSymmetry/gnomon-public/blob/main/results/loop-composition/paper/Composition.pdf#page=8) give the same curvature.

$$
\frac{H_{qq}}{H}\left(\frac{dq}{dm}\right)^2
=\frac{x^2 U''(x)}{U(x)}
=\sum_j P_j\left(r_{j,mm}+r_{j,m}^2-\frac14\right).
$$

The first equality follows from $H_{qq}=U''/(1-q)^3$ and $dq/dm=q(1-q)$. For the second, write $U=\sum_j e^{m/2+r_j(m)}$ and use $x^2 d^2/dx^2=d^2/dm^2-d/dm$. The answer terms are $x$ and $1$. Only the other tokens can bend the curve.

A useful check is to set one outside relative logit to $b+am$. Its contribution to $H$ is $e^b q^{1/2+a}(1-q)^{1/2-a}$. This is a weighted geometric mean times a constant for $|a|\le1/2$. The term bends down for $|a|<1/2$, becomes linear at equality and bends up for $|a|>1/2$. With nonlinear logits the second derivative matters too.

**Limits.** Negative curvature throughout suffices for strict improvement at every interior share. A single chord lying below the curve does not imply negative curvature everywhere. The mixing weight may depend on the input. The [recorded calculation](https://github.com/LocalSymmetry/gnomon-public/tree/main/results/loop-composition) bounds the outside quantities $|r_{j,mm}|+r_{j,m}^2$ by less than $0.207901$ on each of 8,448 stored incoming states. It starts from coefficients derived from rounded states. A uniform guarantee over continuously varied earlier writes is still open.

## 18.7 · A different winner under two loss requirements

[Book statement](https://localsymmetry.github.io/hidden-information-book/study14.html#theorem-18-7) · [22 December version](https://github.com/LocalSymmetry/hidden-information-book/blob/c497789f95b113ea310c662355430f0c922a668b/book/PART_5_HIDDEN_SYMMETRIES.md#L1792-L1806) · [Mass extension](https://github.com/LocalSymmetry/hidden-information-book/blob/5dc86a8d7def621647e9517983d4ef82b1b32057/book/PART_5_HIDDEN_SYMMETRIES.md#L1808-L1840)

**Established.** For aligned positive forecasts let $g_k=\exp(\operatorname{mean}_i\log p_i(k))$ and $Z=\sum_k g_k$. [Chun and Shachter, Example 2, equations (7)–(8)](https://arxiv.org/pdf/1202.3710v1#page=5) give the normalized geometric mean $g/Z$ and equal gain $-\log Z$ at every outcome for ordinary log scores with equal weights. [Neyman and Roughgarden, Theorem 4.1](https://arxiv.org/pdf/2102.07081v2#page=15) give its max-min guarantee. In the binary case this prediction is the logistic transform of the average aligned log odds. Equal gain across outcomes and optimal pooling are established results.

The condition $s_k\ge g_k$ follows by exponentiating the old mean log loss bound at each outcome. This is the log loss instance of a [superprediction set, equation (1.4)](https://arxiv.org/pdf/2302.11905v1#page=5). The decision rule also has a precedent in [Denœux, §2.1.7](https://arxiv.org/pdf/1807.01846v3#page=5) on interval dominance.

**Here.** Fix positive old and new answer masses $M_i,M'_i$ in each view, then choose one common conditional forecast $s$. Protecting both conditional and full mean log loss for every possible answer requires $\rho s_k\ge g_k$, with $\rho=\min(1,\exp(\operatorname{mean}_i\log(M'_i/M_i)))$. Summation gives the exact feasibility test $Z\le\rho$. If feasible, write

$$
s=\frac{Z}{\rho}\frac{g}{Z}+\left(1-\frac{Z}{\rho}\right)u
$$

for a probability vector $u$. This has the form of [Huber’s contamination model as stated by Chen, Gao and Ren, equation (1)](https://arxiv.org/pdf/1511.04144v2#page=1), centered on the logarithmic pool. Here the loss constraints determine the free fraction $1-Z/\rho$.

For any class $b$ the upper share is $(g_b+\rho-Z)/\rho$. Every rival $k$ can simultaneously take its lower share $g_k/\rho$ by setting $u_b=1$. This simultaneous attainment makes the interval comparison exact for this set. For a unique original winner $a$, the best possible lead of $b\ne a$ over all rivals is $(g_b+\rho-Z-g_a)/\rho$. At zero it can only tie. At $\rho=Z$ only the logarithmic pool is possible. The [saved comparisons](https://github.com/LocalSymmetry/gnomon-public/blob/aec78401603363afad0fc2d9ccb21951c592d90b/results/loop-composition/code/mass_room.py) test this on 160 groups with varying hypothetical retention.

## Related terms and evidence

The chapter's 72 entries are directional derivatives for one question at a specified setting. They use the chain rule for a [low-rank update](https://arxiv.org/abs/2106.09685). [Gurnee et al., pp. 7–9](https://arxiv.org/pdf/2607.15495v1#page=7) build their Jacobian lens from averaged Jacobians and define J-space using sparse nonnegative combinations of lens vectors. A live derivative alone does not measure a projection into that space. [Wang et al., p. 6](https://arxiv.org/pdf/2610.10623v2#page=6) analyze how a shared parameter update affects later loops. Credit the signed measurements, reset examples and control comparisons here to the [four-pass experiment](https://github.com/LocalSymmetry/gnomon-public/tree/main/results/loop-composition).

## Reproduce the comparisons

From the book repository, with [the lab dependencies](../requirements.txt) installed, run

```sh
python3 -B labs/chapter18/check.py
python3 -B labs/one_channel.py
python3 -B labs/recordings/check_ouro.py
```

The first script checks rank-deficient regression, an exact stopping tie, two and three readers, 100 beamforming comparisons, exhaustive keys for three groups, numerical curvature in two coordinate systems and a linear program for the best achievable lead. The next two cover the chapter examples and archived measurements. The [public verification scripts](https://github.com/LocalSymmetry/gnomon-public/tree/main/results/loop-composition#reproduce-the-central-checks) include integer interval checks. These checks use stored inputs. They do not rerun the transformer.

For the optional formal check use Lean 4.37.1. The file imports only `Init`.

```sh
lean -DwarningAsError=true labs/chapter18/Collision.lean
```

The three printed axiom reports list only `propext`, `Classical.choice` and `Quot.sound`.

## Scope of the search

The [search record](search.csv) lists 87 successful metadata queries, 41 on arXiv, 45 on OpenAlex and one on Crossref. It includes retrieval caps and returned counts. Counts include duplicates and unrelated hits. We used the titles, selected abstracts, references in the papers and the chapter bibliography to choose sources for equation-level comparison. Page links above point to the versions checked. Preprints are identified by arXiv version where the equations matter. The search was limited by indexing, terminology, result caps and service availability. Some OpenAlex queries were rate-limited. There may be earlier equivalent formulations elsewhere.
