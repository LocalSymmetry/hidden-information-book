# PART II — ENOUGH INFORMATION IS NOT THE SAME AS RELIABLE INFORMATION

In Part I, we asked a binary yes-or-no question: *does the target survive our representation, or did two opposite answers land in the same fiber?* In real engineering, yes-or-no is only half the battle. A feature table can have zero collisions — 100% mathematically invertible — and still fail catastrophically the moment interactions hide from marginal screens, a single sensor gets corrupted, or ordinary measurement noise enters the room.

---

## Chapter 4 — Bits, Surprise, and Invisible Interactions
### *Hartley vs. Shannon Private Bits, XOR, and the Walsh Feature Table*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-4)

> **TL;DR — Diagnostic Card**
> - **Symptom:** Every single column — and every linear regression — shows zero correlation ($R^2 = 0.000$, AUC `0.500`) with your target, even though the columns jointly determine the answer with 100% certainty.
> - **Hidden Cause:** The signal lives purely in higher-order parity interactions (like XOR $Y = X_1 X_2$), which are strictly orthogonal to all linear coordinates; meanwhile naive worst-case ambiguity counts fail to add cleanly across overlapping data sources.
> - **Core Law:** Shannon private information $c_H(T) = H_{\mathrm{Sh}}(X \mid B, M_{-T})$ is supermodular for finite states and deterministic sensors (the max-fiber measure can fail). Under the uniform law, every function on $\{-1, +1\}^d$ decomposes orthogonally into **even** vs. **odd** Walsh products $\chi_S(X) = \prod_{i \in S} X_i$.
> - **5-Minute Check:** Never drop features solely on univariate correlation; check pairwise products and conditional entropy $H_{\mathrm{Sh}}(Y \mid X_1, X_2)$ before declaring a table signal-free.

#### Opening Failure & Intuition

A researcher hands you two independent binary markers $X_1, X_2 \in \{-1, +1\}$ (50/50 each) and a clinical outcome $Y = X_1 X_2$ (parity, with bit $b$ encoded as $(-1)^b$). Your standard EDA script prints:
- `corr(X_1, Y) = 0.000`, `corr(X_2, Y) = 0.000`
- Univariate logistic regression on $X_1$: AUC `0.500`; on $X_2$: AUC `0.500`
- Multiple linear regression on $(X_1, X_2)$: $R^2 = 0.000$!

Every individual column and every nonconstant linear combination has **exact zero correlation** with $Y$, yet $(X_1, X_2)$ determine $Y$ with zero error. How do we measure the "private" information held by overlapping sensor groups — and how do we list every invisible interaction systematically?

#### Exact Mathematics Built From Basics

##### 1. Counting Ambiguity vs. Expected Surprise: Why Shannon Beats Hartley
Suppose $X$ takes finitely many values and $M_1,\dots,M_k$ are deterministic functions of $X$. Write $M_{-T}$ for the sensors retained after losing $T$. The following measures describe the **remaining uncertainty** about $X$. If the full bank leaves uncertainty, subtract the value at $T=\emptyset$ to measure the increase caused by the loss.
1. **Worst-case max-fiber (Hartley):** $c_{\mathrm{disc}}(T) := \log_2 \max_y |\{x : M_{-T}(x) = y\}|$.
2. **Expected surprise (Shannon conditional entropy):** $c_H(T) := H_{\mathrm{Sh}}(X \mid M_{-T}) = -\sum_{x, y} P(x, y)\log_2 P(x \mid y)$.

You might assume both satisfy **supermodularity** ($c(A \cup B) + c(A \cap B) \ge c(A) + c(B)$ — losing two sensor groups together costs at least the sum of losing each alone minus their overlap). **Counterexample on 3 rows:** Take $\mathcal{A} = \{(0,0), (1,0), (0,1)\}$ with $M_1 = x_1$, $M_2 = x_2$:
- Lose $M_1$ alone: knowing $x_2 = 0$ leaves $\{(0,0), (1,0)\}$ $\implies c_{\mathrm{disc}}(\{1\}) = \log_2 2 = 1$.
- Lose $M_2$ alone: knowing $x_1 = 0$ leaves $\{(0,0), (0,1)\}$ $\implies c_{\mathrm{disc}}(\{2\}) = \log_2 2 = 1$.
- Lose BOTH $\{1, 2\}$: the whole universe has 3 states $\implies c_{\mathrm{disc}}(\{1, 2\}) = \log_2 3 \approx 1.585 < 1 + 1 = 2$!

With common side information $B$, the chain rule gives $c_H(T)=H(X\mid B)-H(M_{-T}\mid B)$ because the sensors are deterministic. Joint conditional entropy is submodular in the retained set. Taking complements swaps unions and intersections, and the minus sign reverses the inequality. This proves supermodularity. In our `SCHEMA-CYCLE-01` sample of 200 random supports on four bits, all 200 violated the max-fiber inequality and none violated the Shannon inequality beyond $10^{-10}$ rounding tolerance.

##### 2. Pure Interactions: The Walsh Feature Table
Write out all $4$ rows of $(X_1, X_2) \in \{-1, +1\}^2$ alongside the constant column $1$ and product column $X_1 X_2$:

| Row | $1$ (deg 0) | $X_1$ (deg 1) | $X_2$ (deg 1) | $X_1 X_2$ (deg 2) |
|---:|---:|---:|---:|---:|
| 1 | $+1$ | $-1$ | $-1$ | $+1$ |
| 2 | $+1$ | $-1$ | $+1$ | $-1$ |
| 3 | $+1$ | $+1$ | $-1$ | $-1$ |
| 4 | $+1$ | $+1$ | $+1$ | $+1$ |

Every distinct pair of columns has **exact dot product zero**! In $d$ dimensions, the $2^d$ subset products $\chi_S(X) := \prod_{i \in S} X_i$ form an orthonormal basis under the uniform average for all real-valued functions on $\{-1, +1\}^d$, expanding any target uniquely as $g(X) = \sum_S \hat g(S)\chi_S(X)$ with $\hat g(S) = \mathbb{E}[g(X)\chi_S(X)]$.

Notice one geometric property that unlocks Part III: under global sign flip $X \mapsto -X$,
$$\chi_S(-X) = (-1)^{|S|} \chi_S(X).$$
- **Even-degree interactions** ($|S| = 0, 2, 4, \dots$, like $X_1 X_2$) stay **unchanged** (**even** functions).
- **Odd-degree interactions** ($|S| = 1, 3, 5, \dots$, like $X_1 X_2 X_3$) **flip sign** (**odd** functions).

Part III shows that on the uniform sign cube, every zero-bias feature $\sigma(w^\top X)$ with $\sigma(t)=at+g(t)$ and even $g$ has zero covariance with $X_1X_2X_3$. This includes ReLU, SiLU and GELU. The same holds for linear combinations of these features in one hidden layer.

#### When This Works — and Where It Breaks
- **Strengths:** Gives an exact orthogonal coordinate system for binary interactions and a supermodular bit-accounting law ($H_{\mathrm{Sh}}$) for overlapping data sources.
- **Limitations & Failure Boundaries:** (1) Under any nonuniform law on the sign cube, including independent biased bits, the raw Walsh products $\chi_S(X)$ are no longer mutually orthogonal without orthogonalization. (2) Exhaustive Walsh enumeration scales as $2^d$, so in high dimension we rely on structured probe banks and neural feature learning (Parts III–IV).

#### Practitioner Checklist & Next Bridge
- **Use Shannon conditional entropy $c_H(T)$ to budget overlapping data sources**; reserve max-fiber strictly for zero-error worst-case bounds.
- **Never eliminate features solely on univariate correlation or linear $R^2$.**
- *Next:* Suppose your features *do* contain the answer — what happens if one or two sensors lie, or if individual sensors agree on different rows? Chapter 5 builds fault-tolerant measurement systems from scratch.

#### Sources and contributions for Chapter 4

**What we contribute.** The chapter tests two ways of measuring what a missing sensor costs on the same three states. Its four-source audit and the worked parity table give readers separate checks for lost information and interactions missed by linear screening.

##### Earlier and related work

- [Ralph V. L. Hartley (1928), Transmission of Information](https://onlinelibrary.wiley.com/doi/10.1002/j.1538-7305.1928.tb01236.x). The logarithm of a count of possibilities. Maximizing over surviving sensor readings is an additional conditional convention.
- [Girish N. Nair (2013), A Nonstochastic Information Theory for Communication and State Estimation](https://arxiv.org/abs/1112.3471). Equation (10) gives the worst-case conditional order-zero entropy, crediting Shingin and Ohta [8]. On a finite support it is the log of the largest fiber.
- [Claude E. Shannon (1948), A Mathematical Theory of Communication](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf). Part I defines entropy and conditional entropy and derives the chain rule. Problem 2.1(a) averages over the retained reading.
- [Satoru Fujishige (1978), Polymatroidal dependence structure of a set of random variables](https://www.sciencedirect.com/science/article/pii/S001999587891063X). Joint entropy is submodular as a function of the set of variables. Conditioning on common side information preserves that inequality. Subtracting the entropy of the retained sensors gives the lost-set inequality here.
- [Joseph L. Walsh (1923), A Closed Set of Normal Orthogonal Functions](https://www.maths.ed.ac.uk/~v1ranick/papers/walsh.pdf). Historical source for the Walsh system on the interval. The finite sign-cube formulation uses products of coordinate signs.
- [Ryan O’Donnell (2014, revised 2021), Analysis of Boolean Functions](https://arxiv.org/abs/2105.10386). Chapter 1 gives the parity basis, Fourier inversion and Parseval’s identity under the uniform measure. These are the tools used in Problem 2.1(b).

##### Project records

- [LocalSymmetry / Gnomon (2026), Signal theory laboratory results](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_signal_lab.json). SCHEMA-CYCLE-01 records the three-state example and the 200 sampled supports. The companion signal_data_lab.py specifies the generator and tolerance.

---

## Chapter 5 — Can You Trust Your Measurements?
### *Shadows, Fault-Tolerant Probe Banks, Joint Agreement, and Factorial-Free Derivatives*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-5)

> **TL;DR — Diagnostic Card**
> - **Symptom:** A measurement bank with just enough sensors to identify every state silently outputs the wrong answer when a single sensor glitches — OR two models each look "90% consistent" individually yet disagree jointly.
> - **Hidden Cause:** If a bank recovers a nonconstant target and deleting any one row breaks recovery, then $d_T=1$, and individual agreement does not guarantee *common-coordinate* agreement.
> - **Core Law (`CODE.U1` & `CODE.U2-A`):** Exact recovery under $s$ known erasures and $t$ arbitrary corruptions is possible **if and only if** target-distinct codewords satisfy $d_T \ge 2t + s + 1$; individual agreements $S_1, \dots, S_m$ guarantee only $|\bigcap_i S_i| \ge n - \sum_i (n - |S_i|)$.
> - **5-Minute Check:** Compute the minimum distance between target-distinct measurement signatures (need $\ge 3$ for 1 error, $\ge 5$ for 2 errors), and always measure **joint** agreement rather than marginal pass rates.

#### Opening Failure & Intuition

Walk through **four simple pictures** — no advanced algebra required:

1. **Picture 1 — A measurement is a shadow:** Two different states $x = (1, 0)$ and $y = (0, 1)$ produce the exact same sum $(1, 1)^\top x = (1, 1)^\top y = 1$. A single scalar projection collapses them into one fiber (Chapter 1 again, now seen as *measurement design*).
2. **Picture 2 — A second independent measurement separates them:** Add $(1, -1)^\top x$. The matrix $\begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$ has full rank over $\mathbb{R}$, so noiseless recovery is exact.
3. **Picture 3 — Exact recovery is NOT fault tolerance:** With exactly two measurements for two unknowns, a *single corrupted reading* makes the linear inverse silently return a completely wrong state! To detect or correct faults, you must add **deliberately structured redundancy** so that valid measurement vectors sit far apart in Hamming distance.
4. **Picture 4 — Individual agreement is NOT joint agreement:** Suppose Sensor A matches your reference model on positions $\{1, \dots, 9\}$ (90% agreement) and Sensor B matches on positions $\{2, \dots, 10\}$ (90% agreement). Do they agree *together* on 90% of records? **No** — their joint agreement is only $\{2, \dots, 9\}$ (80%)! With 10 sensors each failing on a different 10% slice, every individual sensor passes a 90% audit while **0% of records are jointly valid!**

<!-- FIG:fig03_codes_svd -->

#### Exact Mathematics Built From Basics

##### 1. Exact Fault-Tolerant Probe Classification (`CODE.U1`)
Let $F : \mathcal{A} \to \Sigma^n$ be a bank of $n$ measurements over a finite alphabet $\Sigma$, and let $T : \mathcal{A} \to \mathcal{Z}$ be the target you need to recover. Define the **target-relevant minimum Hamming distance**:
$$d_T := \min_{T(x) \neq T(x')} d_H\bigl(F(x), F(x')\bigr),$$
the fewest coordinates on which two target-distinct states can differ. For a constant target use $d_T=+\infty$.

> **Theorem 5.1 (Exact Fault-Tolerant Probe Classification — `CODE.U1`).**
> *Exact recovery of $T(x)$ under arbitrary corruption of at most $t$ unknown measurements is possible **if and only if** $d_T \ge 2t + 1$. More generally, exact recovery for every pattern of up to $s$ reported erasures and up to $t$ corruptions among the remaining readings is possible **if and only if***
> $$d_T \;\ge\; 2t + s + 1.$$

*Proof.* Erasing at most $s$ positions reduces each distance by at most $s$. If $d_T\ge 2t+s+1$, the surviving words for different targets have disjoint radius-$t$ balls by the triangle inequality. Conversely, take two signatures for different targets at distance $d_T\le 2t+s$. Erase $\min(s,d_T)$ differing positions. Split the remaining differences into two groups of at most $t$ each and copy one signature on each group. Both targets can now explain the same reading. $\square$

The binary lab uses a shortened Hamming code and its repetition. The project’s `Signs.lean` treats a signed-query implementation of the first construction. `Recovery.lean` proves a general deletion argument for full-state recovery.
- **1-error recovery ($t = 1$):** Requires $d_T \ge 3$. Adding just **5 coded parity checks** to 13 sign measurements produces an $[18, 13, 3]_2$ probe bank (using 18 distinct nonzero 5-bit column signatures) that corrects **every** single-probe corruption uniquely!
- **2-error recovery ($t = 2$):** An $[18, 13, 3]_2$ code CANNOT survive 2 arbitrary errors; you strictly need $d_T \ge 5$ (for example, duplicating and consistency-checking the bank gives $n = 36, d_{\min} = 6$, verifying all $1 + 36 + \binom{36}{2} = 667$ zero-, one-, and two-error patterns with zero failures!).

##### 2. Joint Agreement and What a "Proximity Gap" Actually Means (`CODE.U2-A`)
For $m$ measurement subsets $S_1, \dots, S_m \subseteq \{1, \dots, n\}$, taking complements and applying the union bound gives the following lower bound. Take its maximum with zero for the sharp floor.
$$\left|\bigcap_{i=1}^m S_i\right| \;\ge\; n - \sum_{i=1}^m (n - |S_i|).$$
Now suppose instead of checking all $m$ long sensor tables individually, you test a **single random linear combination** $u_0 + \gamma u_1$ against a structured model class (like low-degree polynomials — a Reed–Solomon code). When can a single random shadow be trusted? Precisely when a **proximity-gap guarantee** holds: a theorem separating observations that share a *common structured explanation* from observations whose probability of accidentally passing the randomized test is bounded by a tiny exceptional probability. Notice the four essential words: **common, structured, specified, bounded.** Checking average marginal distance alone never buys you a proximity gap.

##### 3. When Ordinary Calculus Goes Blind: Factorial-Free Hasse Derivatives (`CODE.U3-A`)
Here is a gem showing that **a measurement can fail because it is the wrong measurement, not because the information is absent.** For any polynomial $f(X) = \sum_{i=0}^n a_i X^i$, expand $f(X + T)$ in powers of a shift $T$ using the binomial theorem:
$$f(X + T) = \sum_{j=0}^n D^{[j]}f(X)\, T^j, \qquad D^{[j]}f(X) = \sum_{i=j}^n \binom{i}{j} a_i X^{i-j}.$$
Over the real numbers, $D^{[j]}f = f^{(j)} / j!$ is just the ordinary Taylor coefficient. **Now work in modulo-2 arithmetic** (binary circuits, error-correcting codes over $\mathbb{F}_2$) and take $f(X) = X^2$:
- Ordinary calculus derivative: $f'(X) = 2X \equiv \mathbf{0} \pmod{2}$! Every higher ordinary derivative vanishes too!
- Factorial-free (Hasse) expansion: $(X + T)^2 = X^2 + 2XT + T^2 \equiv X^2 + T^2 \pmod{2}$, so
  $$D^{[1]}f(X) = 0, \qquad D^{[2]}f(X) = \mathbf{1}!!$$
Ordinary differentiation threw the quadratic signal away by multiplying by $2 \equiv 0$; the factorial-free coefficient $D^{[2]}f$ preserved it cleanly without ever dividing by $j!$.

<!-- PROOF_START: Optional Research Connection — Proximity Gaps, Hasse Jets & Honest Seams -->
Hasse derivatives encode multiplicity by reading coefficients of a shifted polynomial. The calculation above establishes that identity in characteristic two. A claim about a randomized test would also need a specified code, sampling law, acceptance rule and proof of the error bound.

**Honest Seam:** Do **not** conflate continuous neural approximation, fault-tolerant coding, and randomized proximity gaps!
- Chapter 6 uses Euclidean norms and singular values ($\|BA^\dagger\|_2$);
- Fault-tolerant coding uses Hamming distance ($d_T \ge 2t + s + 1$) for exact adversarial decoding;
- Randomized proximity gaps give *probabilistic* soundness over structured finite-field families under explicit hypotheses.
Singular values are not Hamming distances, a Hasse derivative is not a neural-network Hessian, and an elementary distance theorem does not certify a specialized cryptographic security claim. See the full Honest Seams Table in the Appendix and `/theorems.html`.
<!-- PROOF_END -->

#### Worked Example & Executable Python Lab

```python
import numpy as np

# 1. Shadow collision vs. 2-probe separation
x, y = np.array([1, 0]), np.array([0, 1])
P = np.array([[1, 1], [1, -1]])
assert P[0] @ x == P[0] @ y and np.linalg.norm(P @ (x - y)) > 0

# 2. Fault-tolerant binary probe banks: [18,13,3]_2 (1-error) & doubled [36,13,6]_2 (2-error)
P_check = (np.arange(1, 19)[:, None] >> np.arange(5)) & 1  # 18 distinct nonzero 5-bit syndromes
I18 = np.eye(18, dtype=int)
P_check2 = np.block([[P_check, I18], [0 * P_check, I18]])

for A, t in [(P_check, 1), (P_check2, 2)]:
    n = len(A)
    E = np.eye(n + 1, n, dtype=int)  # 0-error + all 1-error patterns
    if t == 2:
        i, j = np.triu_indices(n, 1)
        E = np.vstack([E, E[i] ^ E[j]])  # add all C(n,2) 2-error patterns
    table = {s.tobytes(): e for s, e in zip(E @ A % 2, E)}
    assert len(table) == len(E)  # every syndrome uniquely identifies the error!
    word = np.tile([1, 1, 1] + 15 * [0], n // 18)
    corrupted = word ^ E
    recovered = corrupted ^ np.stack([table[s.tobytes()] for s in corrupted @ A % 2])
    assert np.all(recovered == word)
    print(f"n={n:2d} probes | corrects t={t} errors | exhaustively verified {len(E)} patterns")
```
*Verified output:*
`n=18 probes | corrects t=1 errors | exhaustively verified 19 patterns`
`n=36 probes | corrects t=2 errors | exhaustively verified 667 patterns`

#### When This Works — and Where It Breaks
- **Strengths:** Gives exact, zero-guesswork sensor-redundancy budgets (`2t + s + 1`) and eliminates the silent trap of mistaking marginal agreement for joint consistency.
- **Limitations & Failure Boundaries:** (1) Hamming distance counts changed coordinates over any alphabet, including real readings. The proof allows nonlinear banks. Chapter 6 studies noise bounded or measured in Euclidean norm. (2) The doubled `[36, 13, 6]_2` bank above is intentionally simple for clarity rather than storage-optimal. (3) If more than $t$ sensors fail simultaneously ($> \lfloor (d_T - 1)/2 \rfloor$), nearest-codeword decoding can actively *mis-correct* to the wrong state!

#### Practitioner Checklist & Next Bridge
- **Distinguish recovery ($d_T \ge 1$) from fault tolerance ($d_T \ge 2t + s + 1$).** Budget parity/check measurements explicitly whenever upstream feeds can corrupt.
- **Audit joint intersection $|\bigcap_i S_i|$, never just per-sensor pass rates.**
- *Next:* Now move from discrete bit corruptions to **continuous real-valued noise**: why can an invertible matrix with zero collisions still blow up error by a factor of $15{,}000\times$?

#### Sources and contributions for Chapter 5

**What we contribute.** The chapter translates function correction into a test for a sensor bank and pairs it with a check of how many records all sensors accept together. The project contributes the signed-query implementation and the worked tests for the short and doubled banks.

##### Earlier and related work

- [Richard W. Hamming (1950), Error Detecting and Error Correcting Codes](https://zoo.cs.yale.edu/classes/cs323/doc/Hamming.pdf). Minimum distance, parity checks and single-error correction. The lab selects 18 columns of a binary Hamming check matrix and repeats each codeword for its 36-symbol example.
- [Andreas Lenz, Rawad Bitar, Antonia Wachter-Zeh and Eitan Yaakobi (2021 preprint, 2023 journal), Function-Correcting Codes](https://arxiv.org/abs/2102.03094). Definition 1 already requires distance at least 2t + 1 only between inputs with different function values in a systematic binary code. Theorem 5.1 allows a general measurement map and adds the usual erasure argument.
- [Maurice Fréchet (1935), Généralisation du théorème des probabilités totales](https://www.impan.pl/en/publishing-house/journals-and-series/fundamenta-mathematicae/all/25/0/93246/generalisation-du-theoreme-des-probabilites-totales). Classical bounds on joint events given their marginals. CODE.U2-A follows immediately from Boole’s union bound on the complements and the trivial lower bound zero.
- [Irving S. Reed and Gustave Solomon (1960), Polynomial Codes Over Certain Finite Fields](https://epubs.siam.org/doi/abs/10.1137/0108018). Source of the polynomial evaluation code in the example. A randomized test needs its own probability bound.
- [Swastik Kopparty, Shubhangi Saraf and Sergey Yekhanin (2011), High-Rate Codes with Sublinear-Time Decoding](https://www.ias.edu/sites/default/files/math/csdm/10-11/skopparty_high_rate_codes_2ith_sublinear_time_decoding.pdf). Section 3, Definition 5 gives the Hasse derivative by coefficient extraction in a formal shift. Problem 2.2(c) uses the univariate version in characteristic two.

##### Project records

- [LocalSymmetry / Gnomon (2026), Signs.lean](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/nonlinear-kernels/Signs.lean). Theorems systematic, decode, unique and query_columns treat the project’s 13-bit single-mode message and 18 signed queries. They do not cover the doubled bank.
- [LocalSymmetry / Gnomon (2026), Recovery.lean](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/Recovery.lean). IWSP.deletion_iff_unique and four_iff_two connect deletion injectivity to full-state uniqueness. The proof in the chapter applies the argument to target-distinct pairs and also allows known erasures.

---

## Chapter 6 — Why Some Recoverable Answers Are Practically Unrecoverable
### *Linear Minimax Recovery $\|BA^\dagger\|_2$, SVD Ellipses, Saturated-Core Stable Dilworth, and the $30 \to 35 \to 40$ Cliff*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[EMPIRICAL]`

[Sources and contributions](#sources-and-contributions-for-chapter-6)

> **TL;DR — Diagnostic Card**
> - **Symptom:** Your design matrix passes `np.linalg.matrix_rank` with full rank, yet parameter estimates and test predictions swing wildly across minor data perturbations.
> - **Hidden Cause:** Full rank permits large noise amplification. For an independent standard Gaussian design with $r$ more rows than columns and a fixed unit target, squared amplification has law $1/\chi^2_{r+1}$. Its mean diverges at $r=0$ and $r=1$.
> - **Core Law (`U.2-L` & Gaussian Surplus Law):** Under bounded noise $\|\eta\|_2 \le \varepsilon$, optimal worst-case target recovery error is **exactly** $\varepsilon\|BA^\dagger\|_2$ (when $\ker A \subseteq \ker B$). In the Gaussian family model below, finite second moment of the worst-deletion amplification across all unit targets requires at least two surplus rows on every positive private cut.
> - **5-Minute Check:** First test $\ell\in\operatorname{row}(A)$. If it holds, compute $\kappa(A,\ell)=\|(A^\top)^\dagger\ell\|_2$. Otherwise the worst-case target error is unbounded.

#### Opening Failure & Intuition

Suppose you estimate two unknowns $x = (x_1, x_2)^\top$ from two noisy measurements $y = A_\epsilon x + \eta$ using
$$A_\epsilon = \begin{pmatrix} 1 & 1 \\ 1 & 1 + \epsilon \end{pmatrix}, \qquad \epsilon = 0.001.$$
Is $A_\epsilon$ invertible? **Yes!** Its determinant is $0.001 \neq 0$, its rank is $2$, and Chapter 1's Fiber-Kernel Criterion says $x$ is 100% recoverable. Now actually invert it:
$$A_\epsilon^{-1} = \begin{pmatrix} 1001 & -1000 \\ -1000 & 1000 \end{pmatrix}.$$
For independent centered noise of standard deviation $\sigma=0.01$ in each reading, the error on $x_2$ has standard deviation $0.01\sqrt{1000^2+1000^2}\approx 14.14$. Its MSE is $2{,}000{,}000$ times the variance of one reading.

#### Exact Mathematics Built From Basics

##### 1. The Continuous Analogue of Coding Distance (`U.2-L`)
Let $A : \mathbb{R}^n \to \mathbb{R}^m$ be a linear observation map and $B : \mathbb{R}^n \to \mathbb{R}^p$ be the linear target we want to recover from $z = Ax + \eta$ with $\|\eta\|_2 \le \varepsilon$ (unrestricted $x$).

> **Theorem 6.1 (Linear Target-Recovery Minimax Theorem — `U.2-L`).**
> *The smallest worst-case target recovery error achievable by ANY decoder $D$ (linear or nonlinear!) is exactly*
> $$R_\varepsilon^\star := \inf_D \sup_{x \in \mathbb{R}^n,\, \|\eta\|_2 \le \varepsilon} \|D(Ax + \eta) - Bx\|_2 = \begin{cases} \varepsilon\|B A^\dagger\|_2, & \ker(A) \subseteq \ker(B),\\ +\infty, & \text{otherwise,} \end{cases}$$
> *where $A^\dagger$ is the Moore–Penrose pseudoinverse.*

*Whiteboard proof (5 lines):* If $\ker A \not\subseteq \ker B$, pick $v$ with $Av = 0, Bv \neq 0$; states $\pm t v$ give identical noiseless observations yet targets separated by $2t\|Bv\| \to \infty$. Otherwise $BA^\dagger A = B$, so linear decoder $D(z) = BA^\dagger z$ achieves error $\le \varepsilon\|BA^\dagger\|_2$. Conversely, choose unit $u$ attaining $\|BA^\dagger\|_2$ and set $x_\pm = \pm\varepsilon A^\dagger u$, $\eta_\pm = \mp\varepsilon AA^\dagger u$ (admissible since $AA^\dagger$ is an orthogonal projection): both yield observation $z = 0$ with targets separated by $2\varepsilon\|BA^\dagger u\|$, so Theorem 1.1 (`U.2-R`) forces error $\ge \varepsilon\|BA^\dagger\|_2$. $\square$

Pause and admire `U.2-L` — it is the continuous counterpart of Chapter 5's Hamming distance `CODE.U1` and will echo through every remaining part of this book:
- **$\ker A \subseteq \ker B$** tells you whether information is **present**.
- **$\|B A^\dagger\|_2$** tells you how **reliably** it can be recovered (for a single unit target $\ell$, $\|B A^\dagger\|_2 = \kappa(A, \ell) = \|(A^\top)^\dagger \ell\|_2$, bounded above by $1 / s_{\min}(A)$ from the SVD $A = U\Sigma V^\top$).

<!-- EXPLORE:noise -->

##### 2. The $\chi^2$ Surplus Law & the `30 → 35 → 40` Phase Transition
We now use $n$ for the number of rows and $m$ for the number of columns. For a fixed unit target $\ell\in\mathbb R^m$, let $\kappa(A,\ell)=\min_{A^\top u=\ell}\|u\|_2$, with value $+\infty$ if infeasible. With independent centered unit-variance reading errors independent of the design, $\kappa^2$ is the conditional MSE of the minimum-norm unbiased linear decoder. If $A$ has independent $N(0,1)$ entries and surplus $r=n-m\ge0$, then
$$\kappa(A, \ell)^2 \;\overset{d}{=}\; \frac{1}{\chi^2_{r + 1}}.$$
- **At $r = 0$ (exact square matrix):** $\mathbb{E}[\kappa] = \infty$ (Cauchy-like blowup!).
- **At $r = 1$:** finite mean $\mathbb{E}[\kappa]$, still **infinite expected MSE** $\mathbb{E}[\kappa^2] = \infty$!
- **At $r = 2$:** **first finite expected MSE** $\mathbb{E}[\kappa^2] = 1/(r - 1) = 1$!

Let $W(S)=\sum_{j\in S}W_j$ and $b(S)=\sum_{j\in S}b_j$. The $k$ families jointly span $\mathbb R^m$. Draw all rows independently, with $b_j$ nondegenerate Gaussian draws within $W_j$. Set $c(T)=m-\dim W(T^c)$ and $r_{\min}=\min_{c(T)>0}\{b(T)-s-c(T)\}$. After up to $s$ row erasures, define $K_s(A)=\max_{|D|\le s}1/\sigma_{\min}(A_{-D})$, infinite if any surviving design lacks full column rank. For $p>0$, the Gnomon result in §3.2 of the data modeling treatise gives $\mathbb E[K_s^p]<\infty$ exactly when $b(T)\ge c(T)+s+\lfloor p\rfloor$ on **every cut with $c(T)>0$**. In an essential catalog, meaning $c(\{j\})>0$ for every family, upper Dilworth truncation gives the minimum total number of rows below. We use $p=0$ as shorthand for almost-sure identifiability after erasures.
$$N_s^{(p)} = \max_{\text{partitions }\pi} \sum_{T \in \pi}\bigl(c(T) + s + \lfloor p \rfloor\bigr).$$

**Why exclude zero cuts?** Take two families that both span one scalar. With one erasure and a finite first moment required, three independent standard Gaussian rows suffice. Each surviving pair has inverse length with finite mean, so the maximum over the three pairs also has finite mean. Two rows leave one Gaussian after an erasure, with infinite mean inverse magnitude. Charging both singleton cuts would incorrectly demand four rows. Neither singleton has a private dimension.

For the five families of `even30.json` with $m=26$, $s=4$ and $c(\{j\})=2$, the balanced allocations give three different moment regimes for $K_s$. Separately, `STABLE-CUT-04` part C measured the worst-deletion multiplier for the single target $m_{123}$. The numbers below are medians across its five paired seeds.
- **30 rows, six per family.** At $r_{\min}=0$ the bank is identifiable almost surely, but $\mathbb E[K_s]=\infty$. The median target multiplier was 922,531.
- **35 rows, seven per family.** At $r_{\min}=1$ the mean of $K_s$ is finite and its second moment is infinite. The median target multiplier was 61.95.
- **40 rows, eight per family.** At $r_{\min}=2$ the second moment of $K_s$ is finite. The median target multiplier was 10.62.

<!-- PROOF_START: Saturated-Core Target-Specific Stable Dilworth (Theorem U.5) & Multi-Cut Double Descent -->
For a fixed nonzero target $\ell\in\mathbb R^m$, take independent nondegenerate Gaussian rows in the given families, with no deletions and $p>0$. Following Gnomon A.2–A.3, define the supermodular surplus potential $F_b(S) := b(S) - \dim W(S)$ and let $S_* := \bigcup \{S : F_b(S) = \max_R F_b(R)\}$ be the unique maximal **Saturated Core** ($H_* = W(S_*)$). Then for $\ell \in H_*$, the exact critical moment exponent is:
$$q_*(b; \ell) := 1 + F_b(S_*) - \max_{R \subseteq S_* : \ell \notin W(R)} F_b(R), \qquad \mathbb{E}[\kappa(A, \ell)^p] < \infty \iff p < q_*(b; \ell).$$
**A local interpolation peak.** In ridgeless regression with two independent orthogonal Gaussian blocks, isotropic test inputs and positive independent noise variance, the expected prediction variances add. Take 100 samples and 100,000 features in one block, four samples and four features in the other. The square block alone makes expected prediction variance infinite. For a separate example of help from an orthogonal sensor, see Problem 2.4(a).
<!-- PROOF_END -->

#### Worked Example & Executable Python Lab

```python
import numpy as np

rng = np.random.default_rng(42)
m = 10
ell = np.zeros(m); ell[0] = 1.0

for surplus in [0, 1, 2, 5, 10]:
    n = m + surplus
    kappas_sq = []
    for _ in range(4000):
        A = rng.normal(size=(n, m))
        u = np.linalg.lstsq(A.T, ell, rcond=None)[0]
        kappas_sq.append(float(u @ u))
    arr = np.array(kappas_sq)
    print(f"surplus r={surplus:2d} (n={n:2d}): median={np.median(arr):.3f} | "
          f"p99={np.percentile(arr, 99):.2f} | max={arr.max():.1f}")
```
*Seeded check.* In this run of 4,000 draws per surplus, the largest $\kappa^2$ was about $2.27\times10^8$ at $r=0$ and $104.4$ at $r=2$. These are sample maxima. At $r=2$, $\kappa^2$ has finite mean and infinite variance.

#### When This Works — and Where It Breaks
- **Strengths:** Replaces binary "full rank" checks with the exact minimax sensitivity $\|BA^\dagger\|_2$ and tells you *where* to spend extra measurements ($+2$ per private cut).
- **Limitations & Failure Boundaries:** (1) The exact $1/\chi^2_{r+1}$ law requires independent standard Gaussian rows for this derivation. Other row laws require separate analysis. (2) Ridge regularization trades bias for variance when $\|BA^\dagger\|_2$ is huge — it controls noise amplification but cannot create zero-bias signal in $\ker(A)$.

#### Practitioner Checklist & Next Bridge
- **Check target recoverability first.** Use $\kappa(A,\ell)=\|(A^\top)^\dagger\ell\|_2$ only when $\ell\in\operatorname{row}(A)$.
- **For finite $\mathbb E[K_s^2]$ in the independent Gaussian family model**, budget at least $c(T)+s+2$ rows within each $T$ with $c(T)>0$.
- *Next:* Measurement design determines what can be recovered. In Part III, we discover that **neural network activation functions are themselves geometric measurement designs** — and classify them with a single structure theorem.

#### Sources and contributions for Chapter 6

**What we contribute.** The chapter connects a target-specific recovery bound to sensor allocation after erasures. The Gnomon treatises supply the proposed Gaussian thresholds for overlapping families and individual targets. The paired bank experiment and the orthogonal helper calculation illustrate how an extra row can stabilize a particular answer.

##### Earlier and related work

- [Roger Penrose (1955), A generalized inverse for matrices](https://doi.org/10.1017/S0305004100030401). The generalized inverse and its projection identities underlie the decoder in Theorem 6.1. E. H. Moore’s earlier work is also recognized in the name Moore–Penrose inverse.
- [Simon Foucart and Chunyang Liao (2021 preprint), Optimal Recovery from Inaccurate Data in Hilbert Spaces: Regularize, but what of the Parameter?](https://arxiv.org/abs/2111.02601). Section 1.1 places bounded observation errors and worst-case reconstruction in the optimal recovery literature. Theorem 6.1 here takes unrestricted finite-dimensional states and proves the simple case directly.
- [John I. Marden (2015), Multivariate Statistics: Old School](https://sites.stat.washington.edu/people/mdperlma/542%20Multivariate%20Analysis%20Material/Marden%20Multivariate%20book.pdf). Proposition 8.1 gives the Schur complement of a partitioned Wishart matrix. Rotate a fixed unit target to the first axis. Removing the other m − 1 columns leaves a chi-square variable with n − m + 1 degrees of freedom whose reciprocal is squared amplification.
- [Mikhail Belkin, Daniel Hsu and Ji Xu (2019 preprint), Two models of double descent for weak features](https://arxiv.org/abs/1903.07571). Theorem 1 gives the Gaussian regression risk singularity near interpolation. The example of independent orthogonal blocks adds the separate variance contributions.
- [Tamás Király (2003), Edge-connectivity of undirected and directed hypergraphs](https://tkiraly.web.elte.hu/pub/tkiraly_thesis.pdf). Equation (2.10) defines upper Dilworth truncation by a maximum over partitions. Proposition 2.14 credits Lovász for its supermodularity properties. This accounts for the combinatorial operation once the cut demands are known.

##### Project records

- [LocalSymmetry / Gnomon (2026), From Hidden-Information Recovery to Invariant Statistical Discovery: Extending Gnomon Signal Theory to Data Modeling & Unknown Pattern Discovery](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/neural-signal-discovery-and-info-theory/treatises/SIGNAL_THEORY_DATA_MODELING.md). Section 3.2, results 14–16, states the independent Gaussian family model, the worst-deletion moment threshold on positive private cuts and the essential-catalog budget. These are project results, with the partition step inherited from truncation theory.
- [LocalSymmetry / Gnomon (2026), Neural Signal Discovery Theory: Why Neural Networks Work and How to Generalize Them to All Data Discovery](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/neural-signal-discovery-and-info-theory/treatises/NEURAL_SIGNAL_DISCOVERY_THEORY.md). Section 2.3, A.2–A.3, gives the saturated set and the target-specific surplus exponent for independent Gaussian rows. A.4 treats deletions separately. Use this definition of the exponent when reading the chapter.
- [LocalSymmetry / Gnomon (2026), Signal theory laboratory results](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_signal_lab.json). STABLE-CUT-04, part C, stores five paired seed runs on the even30 families. The reported target multipliers use the field kappa_m123. A finite sample cannot establish an infinite moment.

---

## Part II Practice Problems & Worked Solutions

The exercises use the methods and sources in [Chapter 4](https://localsymmetry.github.io/hidden-information-book/ch04.html#sources-and-contributions-for-chapter-4), [Chapter 5](https://localsymmetry.github.io/hidden-information-book/ch05.html#sources-and-contributions-for-chapter-5), [Chapter 6](https://localsymmetry.github.io/hidden-information-book/ch06.html#sources-and-contributions-for-chapter-6). The numerical examples and worked solutions are Gnomon teaching materials.
### *Private Bits, Fault-Tolerant Probes, Joint Agreement, Hasse Derivatives, and SVD Conditioning*

These four problems test the boundary between *discrete exact recovery* (Chapters 4–5) and *continuous noise conditioning* (Chapter 6).

<!-- PROBLEM_START: 2.1 | ★ Computation | Shannon vs. Hartley Supermodularity & Binary Walsh Expansion -->
**(a)** Consider the 3-row uniform universe $\Omega = \{(0, 0), (1, 0), (0, 1)\}$ with two binary columns $X_1, X_2$. Compute:
1. The Hartley max-fiber private capacities $c_{\mathrm{disc}}(\{1\})$, $c_{\mathrm{disc}}(\{2\})$, and $c_{\mathrm{disc}}(\{1, 2\})$, showing directly that **supermodularity fails** ($c_{\mathrm{disc}}(\{1,2\}) < c_{\mathrm{disc}}(\{1\}) + c_{\mathrm{disc}}(\{2\})$).
2. The Shannon conditional-entropy private bits $c_{\mathrm{Sh}}(\{1\}) = H(X_1, X_2 \mid X_2)$, $c_{\mathrm{Sh}}(\{2\}) = H(X_1, X_2 \mid X_1)$, and $c_{\mathrm{Sh}}(\{1, 2\}) = H(X_1, X_2)$, verifying that **supermodularity holds**!

**(b)** Let $X_1, X_2 \in \{-1, +1\}$ be independent uniform bits and let $f(X_1, X_2) = \mathbf{1}_{X_1 = +1,\, X_2 = +1}$ (binary AND). Compute all four Walsh coefficients $\hat f(\emptyset), \hat f(\{1\}), \hat f(\{2\}), \hat f(\{1,2\})$, verify Parseval's identity $\sum_S \hat f(S)^2 = \mathbb{E}[f^2]$, and compute the **exact fraction of $\operatorname{Var}(f)$** that *every* purely additive model $a_0 + a_1 X_1 + a_2 X_2$ must miss.

<!-- SOLUTION_START: Show Worked Solution (Problem 2.1) -->
**(a) Hartley vs. Shannon on $\Omega = \{(0,0), (1,0), (0,1)\}$:**  
1. *Hartley max-fiber capacity* ($c_{\mathrm{disc}}(T) = \log_2 \max_w |F_{T^c}^{-1}(w)|$):
   - For $T = \{1\}$ ($T^c = \{2\}$): $X_2 = 0$ has fiber $\{(0,0),(1,0)\}$ of size $2$, and $X_2 = 1$ has fiber $\{(0,1)\}$ of size $1$. Thus $c_{\mathrm{disc}}(\{1\}) = \log_2 2 = \mathbf{1}$.
   - By symmetry, $c_{\mathrm{disc}}(\{2\}) = \log_2 2 = \mathbf{1}$.
   - For $T = \{1, 2\}$ ($T^c = \emptyset$): the single fiber is all of $\Omega$ of size $3$, so $c_{\mathrm{disc}}(\{1,2\}) = \log_2 3 \approx \mathbf{1.5850} < 1 + 1 = 2$ — **supermodularity fails!**
2. *Shannon private bits* ($c_{\mathrm{Sh}}(T) = H(X_1, X_2 \mid X_{T^c})$):
   - Given $X_2 = 0$ (probability $2/3$), $X_1$ is uniform on $\{0, 1\}$ ($1$ bit); given $X_2 = 1$ (probability $1/3$), $X_1 = 0$ deterministically ($0$ bits). Thus
     $$c_{\mathrm{Sh}}(\{1\}) = \frac{2}{3}(1) + \frac{1}{3}(0) = \frac{2}{3} \approx \mathbf{0.6667}, \qquad c_{\mathrm{Sh}}(\{2\}) = \frac{2}{3}.$$
   - Meanwhile $c_{\mathrm{Sh}}(\{1, 2\}) = \log_2 3 \approx \mathbf{1.5850} > \frac{2}{3} + \frac{2}{3} = \mathbf{1.3333}$ — **supermodularity holds strictly!**

**(b) Exact Walsh Expansion of Binary AND:**  
Averaging over the 4 equally likely points $\{(-1,-1), (-1,+1), (+1,-1), (+1,+1)\}$ where $f$ equals $(0, 0, 0, 1)$:
$$\hat f(\emptyset) = \frac{1}{4}, \quad \hat f(\{1\}) = \frac{1}{4}, \quad \hat f(\{2\}) = \frac{1}{4}, \quad \hat f(\{1,2\}) = \frac{1}{4},$$
i.e., $f(X_1, X_2) = \frac{1}{4}(1 + X_1 + X_2 + X_1 X_2)$.  
- *Parseval check:* $\sum_S \hat f(S)^2 = 4 \cdot \left(\frac{1}{4}\right)^2 = \frac{1}{4} = \mathbb{E}[f^2]$.  
- *Missed variance:* $\operatorname{Var}(f) = \mathbb{E}[f^2] - (\mathbb{E}[f])^2 = \frac{1}{4} - \frac{1}{16} = \frac{3}{16}$. Because the Walsh basis is orthonormal, the best additive model captures $\hat f(\{1\})^2 + \hat f(\{2\})^2 = \frac{2}{16}$ and misses $\hat f(\{1,2\})^2 = \frac{1}{16}$ — an irreducible **$\frac{1/16}{3/16} = \frac{1}{3} \approx \mathbf{33.33\%}$** of variance!
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 2.2 | ★★ Whiteboard Proof | Syndrome Decoding, `CODE.U1` Boundary & Mod-2 Hasse Derivatives -->
**(a)** Let $H \in \mathbb{F}_2^{3\times 7}$ be the Hamming `[7,4,3]_2` parity-check matrix whose $j$-th column ($j = 1, \dots, 7$) is the 3-bit binary representation of $j$ with least-significant bit on top:
$$H = \begin{pmatrix} 1 & 0 & 1 & 0 & 1 & 0 & 1 \\ 0 & 1 & 1 & 0 & 0 & 1 & 1 \\ 0 & 0 & 0 & 1 & 1 & 1 & 1 \end{pmatrix}.$$
Assume at most one error. You receive the 7-sensor vector $y = (1, 1, 0, 1, 0, 1, 1)^\top$. Compute the syndrome $s = H y \pmod 2$, pinpoint the corrupted sensor index $j_*$, and recover the unique clean codeword $\hat c$.

**(b)** *(Whiteboard proof, $\le 5$ lines)* Using Theorem 5.1 (`CODE.U1`), prove why a probe bank with target-relevant minimum distance $d_T = 4$ can exactly recover under $(t = 1\text{ corruption},\; s = 1\text{ known erasure})$ and why at most $3$ corruptions without erasures cannot silently change the target to another valid target, yet **cannot** uniquely recover under $t = 2$ unknown corruptions.

**(c)** Over $\mathbb{F}_2$, consider the polynomial $f(X) = X^4 + X^3 + X^2 + X$. Compute the ordinary calculus derivatives $f'(X)$ and $f''(X) \pmod 2$, and then compute all four factorial-free **Hasse derivatives** $D^{[1]}f, D^{[2]}f, D^{[3]}f, D^{[4]}f \pmod 2$ using $D^{[j]}f(X) = \sum_{i=j}^4 \binom{i}{j} a_i X^{i-j} \pmod 2$. Which term vanishes under *all three* of $D^{[1]}, D^{[2]}, D^{[3]}$ and is rescued only by $D^{[4]}$?

<!-- SOLUTION_START: Show Worked Solution (Problem 2.2) -->
**(a) `[7,4,3]_2` Syndrome Decoding:**  
Multiply $H y \pmod 2$ by summing the columns where $y_j = 1$ (columns $1, 2, 4, 6, 7$):
- Row 1 (bit 0): $1 + 0 + 0 + 0 + 1 = 2 \equiv \mathbf{0} \pmod 2$
- Row 2 (bit 1): $0 + 1 + 0 + 1 + 1 = 3 \equiv \mathbf{1} \pmod 2$
- Row 3 (bit 2): $0 + 0 + 1 + 1 + 1 = 3 \equiv \mathbf{1} \pmod 2$

Thus $s = (0, 1, 1)^\top$, which equals $0\cdot 1 + 1\cdot 2 + 1\cdot 4 = \mathbf{6}$ (column 6!). Flipping bit 6 recovers the unique clean codeword **$\hat c = (1, 1, 0, 1, 0, 0, 1)^\top$** (verify: $H \hat c \equiv (0,0,0)^\top \pmod 2$).

**(b) Exact `CODE.U1` Boundary at $d_T = 4$:**  
1. *For $(t=1, s=1)$:* $2t + s + 1 = 2(1) + 1 + 1 = 4 \le d_T$, so deleting the $1$ erased coordinate leaves distance $\ge 3$, keeping radius-1 corruption balls for different targets disjoint (exact recovery).
2. *Protection against a silent target change:* Changing $1, 2$, or $3$ coordinates of any valid codeword moves strictly less than $d_T = 4$, so it can never land on a target-distinct valid codeword.
3. *Failure at $t = 2$:* $2t + 1 = 5 > 4 = d_T$. Pick target-distinct $x, x'$ with $d_H(F(x), F(x')) = 4$; a hybrid vector matching $F(x)$ on $2$ of the $4$ differing coordinates and $F(x')$ on the other $2$ sits at distance $2$ from both, breaking unique recovery. $\square$

**(c) Ordinary vs. Hasse Derivatives over $\mathbb{F}_2$:**  
- *Ordinary derivatives mod 2:* $f'(X) = 4X^3 + 3X^2 + 2X + 1 \equiv \mathbf{X^2 + 1}$, and $f''(X) = 2X \equiv \mathbf{0}$ (every higher ordinary derivative is identically $0$ — completely blind to both $X^4$ and $X^2$!).
- *Factorial-free Hasse derivatives mod 2* (watch binomial parities carefully — $\binom{4}{2} = 6 \equiv 0 \pmod 2$!):
  - $D^{[1]}f(X) = \binom{4}{1}X^3 + \binom{3}{1}X^2 + \binom{2}{1}X + \binom{1}{1} \equiv \mathbf{X^2 + 1}$,
  - $D^{[2]}f(X) = \binom{4}{2}X^2 + \binom{3}{2}X + \binom{2}{2} \equiv 6X^2 + 3X + 1 \equiv \mathbf{X + 1}$,
  - $D^{[3]}f(X) = \binom{4}{3}X + \binom{3}{3} \equiv 4X + 1 \equiv \mathbf{1}$,
  - $D^{[4]}f(X) = \binom{4}{4} \equiv \mathbf{1}$.

Notice the sharp surprise: **$X^4$ vanishes under $D^{[1]}, D^{[2]}$, AND $D^{[3]}$** (because $\binom{4}{1} = 4, \binom{4}{2} = 6, \binom{4}{3} = 4$ are all even!), and is rescued strictly at $D^{[4]}f = 1$ — which is why characteristic-2 Hasse jets must retain higher orders!
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 2.3 | ★★★ Debugging Clinic | Active Mis-Correction & Marginal-vs-Joint Overlap -->
**(a) When Error Correction Actively Makes Things Worse:** Using the `[7,4,3]_2` code from Problem 2.2 ($d_{\min} = 3, t = 1$), start from the valid all-zero codeword $c = (0,0,0,0,0,0,0)^\top$ and suppose **two** sensors fail simultaneously at positions $1$ and $2$, yielding $y = (1,1,0,0,0,0,0)^\top$. Run the 1-error syndrome decoder on $y$. What codeword $\hat c$ does it output, how many bits are now wrong, and why did it emit **no error flag**?

**(b) Passing Every Individual Audit With 0% Joint Agreement:** Construct four explicit sensor agreement subsets $S_1, S_2, S_3, S_4 \subseteq \{1, 2, 3, 4\}$ such that **every single sensor passes `75%` of records** (`|S_i| = 3`), yet their joint intersection $\bigcap_{i=1}^4 S_i$ is **empty (`0%`)**, attaining `CODE.U2-A`'s union bound with equality. Then compute the minimum individual pass rate $p$ needed across $m = 10$ sensors to *guarantee* at least **`50%` joint agreement** from `CODE.U2-A` alone.

<!-- SOLUTION_START: Show Worked Solution (Problem 2.3) -->
**(a) Silent Mis-Correction Above Radius $t = 1$:**  
Multiply $H y \pmod 2$ for $y = (1,1,0,0,0,0,0)^\top$:
$$s = \text{col}_1 + \text{col}_2 = \begin{pmatrix} 1 \\ 0 \\ 0 \end{pmatrix} + \begin{pmatrix} 0 \\ 1 \\ 0 \end{pmatrix} = \begin{pmatrix} 1 \\ 1 \\ 0 \end{pmatrix} \;\longleftrightarrow\; \text{position } \mathbf{3}!$$
The 1-error decoder dutifully flips coordinate $3$, outputting **$\hat c = (1, 1, 1, 0, 0, 0, 0)^\top$**. Because $H \hat c \equiv 0 \pmod 2$, $\hat c$ is a completely valid codeword — so the decoder raises **zero alarms** while actively turning a 2-bit corruption into a **3-bit wrong answer**! (Lesson: a perfect 1-error code like `[7,4,3]_2` packs the entire space with radius-1 balls, leaving no uncovered syndromes to detect 2-bit faults.)

**(b) Exact Joint-Overlap Construction & 10-Sensor Threshold:**  
Set $S_i := \{1, 2, 3, 4\} \setminus \{i\}$ for $i = 1, 2, 3, 4$:
$$S_1 = \{2,3,4\},\quad S_2 = \{1,3,4\},\quad S_3 = \{1,2,4\},\quad S_4 = \{1,2,3\}.$$
Each sensor passes $3/4 = \mathbf{75\%}$ of records, yet every record fails at least one sensor, so $|\bigcap_{i=1}^4 S_i| = \mathbf{0} = 4 - 4(4 - 3)$ (matching `CODE.U2-A` with equality!).  
For $m = 10$ sensors each passing fraction $p$ of $n$ records, `CODE.U2-A` guarantees:
$$\frac{1}{n}\left|\bigcap_{i=1}^{10} S_i\right| \;\ge\; 1 - 10(1 - p) \;\ge\; 0.50 \quad \Longleftrightarrow \quad 1 - p \le 0.05 \quad \Longleftrightarrow \quad p \;\ge\; \mathbf{95\%}!$$
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 2.4 | ★★★★ Systems Challenge | Target-Specific Conditioning `U.2-L`, Orthogonal Helper Miracle & Multi-Cut Budget -->
**(a) Global Condition Number vs. Target-Specific $\kappa(A, \ell)$:** Consider estimating $x = (x_1, x_2)^\top$ from $y = A x + \eta$ ($\|\eta\|_2 \le \varepsilon$) with $\epsilon = 10^{-3}$ and
$$A = \begin{pmatrix} 1 & 1 \\ 1 & 1 + \epsilon \end{pmatrix}.$$
1. Compute the target-specific noise amplification $\kappa(A, \ell) = \|(A^\top)^\dagger \ell\|_2$ (Theorem 6.1, `U.2-L`) for **two** unit targets: $\ell_1 = e_1 = (1, 0)^\top$ and $\ell_{\mathrm{sum}} = \frac{1}{\sqrt{2}}(1, 1)^\top$. Why is $\kappa(A, \ell_{\mathrm{sum}}) < 1$ even though $\operatorname{cond}(A) \approx 4{,}002$?
2. **The Orthogonal Helper Miracle:** Now append ONE extra row $a_3^\top = (0, 1)$ — a sensor that measures **purely $x_2$** and has **zero inner product** with your target $\ell_1 = e_1$! Form $A_{\mathrm{new}} = \begin{pmatrix} 1 & 1 \\ 1 & 1+\epsilon \\ 0 & 1 \end{pmatrix}$, compute $\kappa(A_{\mathrm{new}}, e_1) = \sqrt{\bigl((A_{\mathrm{new}}^\top A_{\mathrm{new}})^{-1}\bigr)_{11}}$, and calculate the exact factor by which worst-case recovery error on $x_1$ drops!

**(b) Multi-Cut Surplus Budget (`U.5`):** Under the independent Gaussian family model, a 4-family monitoring system has private dimensions $c(\{j\}) = 3$ for each family $j \in \{1, 2, 3, 4\}$ and must survive $s = 2$ adversarial row erasures. Using Stable Dilworth Truncation $N_s^{(p)} = \max_\pi \sum_{T \in \pi}(c(T) + s + \lfloor p \rfloor)$, compute the lower bounds on total rows imposed by the four singleton cuts for: (i) algebraic identifiability ($p = 0$), (ii) finite expected error ($p = 1$), and (iii) finite expected MSE ($p = 2$).

<!-- SOLUTION_START: Show Worked Solution (Problem 2.4) -->
**(a) Target-Specific Conditioning & The Orthogonal Helper Miracle:**  
1. Since $A$ is square invertible with $A^{-1} = \frac{1}{\epsilon}\begin{pmatrix} 1+\epsilon & -1 \\ -1 & 1 \end{pmatrix}$ and $(A^\top)^\dagger = A^{-\top}$:
   - For $\ell_1 = e_1$: $A^{-\top} e_1 = \frac{1}{\epsilon}\begin{pmatrix} 1+\epsilon \\ -1 \end{pmatrix} = \begin{pmatrix} 1001 \\ -1000 \end{pmatrix}$, so
     $$\kappa(A, e_1) = \sqrt{1001^2 + 1000^2} \approx \mathbf{1{,}414.92}.$$
   - For $\ell_{\mathrm{sum}} = \frac{1}{\sqrt{2}}(1, 1)^\top$: notice row 1 of $A$ is literally $(1, 1) = \sqrt{2}\,\ell_{\mathrm{sum}}^\top$, so $A^{-\top}\ell_{\mathrm{sum}} = \frac{1}{\sqrt{2}}(1, 0)^\top$ and
     $$\kappa(A, \ell_{\mathrm{sum}}) = \frac{1}{\sqrt{2}} \approx \mathbf{0.7071} \quad (\text{about }2{,}001\times\text{ smaller than for }e_1).$$
     Global $\operatorname{cond}(A) \approx 4{,}002$ describes the worst direction, not your specific target $\ell_{\mathrm{sum}}$!
2. *Appending the orthogonal helper $(0, 1)$:* Compute the normal matrix (letting $\epsilon \to 0$ first, then checking exact $\epsilon = 10^{-3}$):
   $$A_{\mathrm{new}}^\top A_{\mathrm{new}} \approx \begin{pmatrix} 2 & 2 \\ 2 & 3 \end{pmatrix} \;\Longrightarrow\; (A_{\mathrm{new}}^\top A_{\mathrm{new}})^{-1} \approx \frac{1}{2}\begin{pmatrix} 3 & -2 \\ -2 & 2 \end{pmatrix} = \begin{pmatrix} 1.5 & -1 \\ -1 & 1 \end{pmatrix}.$$
   Retaining $\epsilon$ gives $\kappa(A_{\mathrm{new}},e_1)=\sqrt{(3+2\epsilon+\epsilon^2)/(2+\epsilon^2)}\approx 1.225153$. At $\epsilon=10^{-3}$ the exact reduction factor is $\sqrt{2{,}002{,}001\,(2+\epsilon^2)/(3+2\epsilon+\epsilon^2)}\approx 1{,}154.89$. The third reading pins down the nuisance coordinate $x_2$.

**(b) Multi-Cut Surplus Budgets:**  
Summing the four singleton requirements gives $4(3+2+r)=4(5+r)$. The counts below are lower bounds. They are exact if the balanced allocations also satisfy every larger cut. For example, they are attained for four mutually orthogonal three-dimensional families spanning $\mathbb R^{12}$.
- Algebraic identifiability ($r=0$) requires at least $4\times5=\mathbf{20}$ rows.
- A finite first moment of $K_s$ ($r=1$) requires at least $4\times6=\mathbf{24}$ rows.
- A finite second moment of $K_s$ ($r=2$) requires at least $4\times7=\mathbf{28}$ rows. Allocating all eight extra rows to Family 1 leaves the other singleton requirements unsatisfied.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->
