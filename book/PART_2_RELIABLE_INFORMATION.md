# PART II — ENOUGH INFORMATION IS NOT THE SAME AS RELIABLE INFORMATION

In Part I, we asked a binary yes-or-no question: *does the target survive our representation, or did two opposite answers land in the same fiber?* In real engineering, yes-or-no is only half the battle. A feature table can have zero collisions — 100% mathematically invertible — and still fail catastrophically the moment interactions hide from marginal screens, a single sensor gets corrupted, or ordinary measurement noise enters the room.

---

## Chapter 4 — Bits, Surprise, and Invisible Interactions
### *Hartley vs. Shannon Private Bits, XOR, and the Walsh Feature Table*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** Every single column — and every linear regression — shows zero correlation ($R^2 = 0.000$, AUC `0.500`) with your target, even though the columns jointly determine the answer with 100% certainty.
> - **Hidden Cause:** The signal lives purely in higher-order parity interactions (like XOR $Y = X_1 X_2$), which are strictly orthogonal to all linear coordinates; meanwhile naive worst-case ambiguity counts fail to add cleanly across overlapping data sources.
> - **Core Law:** Shannon private information $c_H(T) = H_{\mathrm{Sh}}(X \mid B, M_{-T})$ is exact supermodular (unlike worst-case Hartley max-fiber), and every function on $\{-1, +1\}^d$ decomposes orthogonally into **even** vs. **odd** Walsh products $\chi_S(X) = \prod_{i \in S} X_i$.
> - **5-Minute Check:** Never drop features solely on univariate correlation; check pairwise products and conditional entropy $H_{\mathrm{Sh}}(Y \mid X_1, X_2)$ before declaring a table signal-free.

#### Opening Failure & Intuition

A researcher hands you two independent binary markers $X_1, X_2 \in \{-1, +1\}$ (50/50 each) and a clinical outcome $Y = X_1 X_2$ (gene-gene epistasis / XOR). Your standard EDA script prints:
- `corr(X_1, Y) = 0.000`, `corr(X_2, Y) = 0.000`
- Univariate logistic regression on $X_1$: AUC `0.500`; on $X_2$: AUC `0.500`
- Multiple linear regression on $(X_1, X_2)$: $R^2 = 0.000$!

Every individual column and every linear combination has **exact zero correlation** with $Y$, yet $(X_1, X_2)$ determine $Y$ with zero error. How do we measure the "private" information held by overlapping sensor groups — and how do we list every invisible interaction systematically?

#### Exact Mathematics Built From Basics

##### 1. Counting Ambiguity vs. Expected Surprise: Why Shannon Beats Hartley
Suppose a discrete state $X$ is observed through sensors $M_1, \dots, M_k$. If you lose subset $T \subseteq \{1, \dots, k\}$ and retain $M_{-T}$, there are two ways to price the **private information** visible only to $T$:
1. **Worst-case max-fiber (Hartley):** $c_{\mathrm{disc}}(T) := \log_2 \max_y |\{x : M_{-T}(x) = y\}|$.
2. **Expected surprise (Shannon conditional entropy):** $c_H(T) := H_{\mathrm{Sh}}(X \mid M_{-T}) = -\sum_{x, y} P(x, y)\log_2 P(x \mid y)$.

You might assume both satisfy **supermodularity** ($c(A \cup B) + c(A \cap B) \ge c(A) + c(B)$ — losing two sensor groups together costs at least the sum of losing each alone minus their overlap). **Counterexample on 3 rows:** Take $\mathcal{A} = \{(0,0), (1,0), (0,1)\}$ with $M_1 = x_1$, $M_2 = x_2$:
- Lose $M_1$ alone: knowing $x_2 = 0$ leaves $\{(0,0), (1,0)\}$ $\implies c_{\mathrm{disc}}(\{1\}) = \log_2 2 = 1$.
- Lose $M_2$ alone: knowing $x_1 = 0$ leaves $\{(0,0), (0,1)\}$ $\implies c_{\mathrm{disc}}(\{2\}) = \log_2 2 = 1$.
- Lose BOTH $\{1, 2\}$: the whole universe has 3 states $\implies c_{\mathrm{disc}}(\{1, 2\}) = \log_2 3 \approx 1.585 < 1 + 1 = 2$!

In our `SCHEMA-CYCLE-01` audit, Hartley max-fiber violated supermodularity on **200/200** random 4-source schemas, whereas **Shannon private information $c_H(T) = H_{\mathrm{Sh}}(X \mid B, M_{-T})$ is ALWAYS supermodular** (`0/200` violations, by strong subadditivity of conditional entropy).

##### 2. Pure Interactions: The Walsh Feature Table
Write out all $4$ rows of $(X_1, X_2) \in \{-1, +1\}^2$ alongside the constant column $1$ and product column $X_1 X_2$:

| Row | $1$ (deg 0) | $X_1$ (deg 1) | $X_2$ (deg 1) | $X_1 X_2$ (deg 2) |
|---:|---:|---:|---:|---:|
| 1 | $+1$ | $-1$ | $-1$ | $+1$ |
| 2 | $+1$ | $-1$ | $+1$ | $-1$ |
| 3 | $+1$ | $+1$ | $-1$ | $-1$ |
| 4 | $+1$ | $+1$ | $+1$ | $+1$ |

Every distinct pair of columns has **exact dot product zero**! In $d$ dimensions, the $2^d$ subset products $\chi_S(X) := \prod_{i \in S} X_i$ form an orthonormal basis of all functions on $\{-1, +1\}^d$, expanding any target uniquely as $g(X) = \sum_S \hat g(S)\chi_S(X)$ with $\hat g(S) = \mathbb{E}[g(X)\chi_S(X)]$.

Notice one geometric property that unlocks Part III: under global sign flip $X \mapsto -X$,
$$\chi_S(-X) = (-1)^{|S|} \chi_S(X).$$
- **Even-degree interactions** ($|S| = 0, 2, 4, \dots$, like $X_1 X_2$) stay **unchanged** (**even** functions).
- **Odd-degree interactions** ($|S| = 1, 3, 5, \dots$, like $X_1 X_2 X_3$) **flip sign** (**odd** functions).

In Part III, we will prove that every unbiased neural activation whose nonlinear part is purely even (ReLU, SiLU, GELU) has **exact zero** correlation with $X_1 X_2 X_3$ — forever.

#### When This Works — and Where It Breaks
- **Strengths:** Gives an exact orthogonal coordinate system for binary interactions and a supermodular bit-accounting law ($H_{\mathrm{Sh}}$) for overlapping data sources.
- **Limitations & Failure Boundaries:** (1) On correlated (non-independent) binary features, the raw Walsh products $\chi_S(X)$ are no longer mutually orthogonal without orthogonalization. (2) Exhaustive Walsh enumeration scales as $2^d$, so in high dimension we rely on structured probe banks and neural feature learning (Parts III–IV).

#### Practitioner Checklist & Next Bridge
- **Use Shannon conditional entropy $c_H(T)$ to budget overlapping data sources**; reserve max-fiber strictly for zero-error worst-case bounds.
- **Never eliminate features solely on univariate correlation or linear $R^2$.**
- *Next:* Suppose your features *do* contain the answer — what happens if one or two sensors lie, or if individual sensors agree on different rows? Chapter 5 builds fault-tolerant measurement systems from scratch.

---

## Chapter 5 — Can You Trust Your Measurements?
### *Shadows, Fault-Tolerant Probe Banks, Joint Agreement, and Factorial-Free Derivatives*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** A measurement bank with just enough sensors to identify every state silently outputs the wrong answer when a single sensor glitches — OR two models each look "90% consistent" individually yet disagree jointly.
> - **Hidden Cause:** Minimal measurements have Hamming distance $d_T = 1$ (overlapping error balls), and individual agreement does not guarantee *common-coordinate* agreement.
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
the fewest coordinates on which two target-distinct states can differ.

> **Theorem 5.1 (Exact Fault-Tolerant Probe Classification — `CODE.U1`).**
> *Exact recovery of $T(x)$ under arbitrary corruption of at most $t$ unknown measurements is possible **if and only if** $d_T \ge 2t + 1$. More generally, exact recovery under $s$ known erasures (missing sensors) and $t$ unknown corruptions is possible **if and only if***
> $$d_T \;\ge\; 2t + s + 1.$$

*Whiteboard proof (5 lines):* This is Theorem 1.1 (`U.2-R`) in Hamming geometry! If $d_T \ge 2t + 1$, no observation can lie within radius $t$ of two target-distinct signatures by the triangle inequality, so the corruption balls $\mathcal{B}_t(x)$ are disjoint. Conversely, if $d_H(F(x), F(x')) \le 2t$, split their differing coordinates into two sets of size $\le t$ and build a hybrid vector matching $F(x)$ on one half and $F(x')$ on the other — it sits inside $\mathcal{B}_t(x) \cap \mathcal{B}_t(x')$, breaking unique recovery. Deleting $s$ known erased positions reduces distance by at most $s$, giving $d_T - s \ge 2t + 1$. $\square$

Look at how sharply this prices redundancy in binary probe banks (`Signs.lean` and `Recovery.lean` in our formal archive):
- **1-error recovery ($t = 1$):** Requires $d_T \ge 3$. Adding just **5 coded parity checks** to 13 sign measurements produces an $[18, 13, 3]_2$ probe bank (using 18 distinct nonzero 5-bit column signatures) that corrects **every** single-probe corruption uniquely!
- **2-error recovery ($t = 2$):** An $[18, 13, 3]_2$ code CANNOT survive 2 arbitrary errors; you strictly need $d_T \ge 5$ (for example, duplicating and consistency-checking the bank gives $n = 36, d_{\min} = 6$, verifying all $1 + 36 + \binom{36}{2} = 667$ zero-, one-, and two-error patterns with zero failures!).

##### 2. Joint Agreement and What a "Proximity Gap" Actually Means (`CODE.U2-A`)
For $m$ measurement subsets $S_1, \dots, S_m \subseteq \{1, \dots, n\}$, taking complements and applying the union bound gives the exact elementary joint-agreement floor:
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
In cryptographic proof systems (such as interleaved Reed–Solomon proximity gaps over prime and binary fields), verifying soundness from a single random linear probe relies on lifting evaluations into higher-order characteristic-free Hasse jets (avoiding division by $j!$, which breaks in characteristic 2) and quotienting out resolved evaluation marks.

**Honest Seam:** Do **not** conflate continuous neural approximation, fault-tolerant coding, and randomized proximity gaps!
- Continuous recovery uses Euclidean/KL norms and singular values ($\|BA^\dagger\|_2$);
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
- **Limitations & Failure Boundaries:** (1) Hard Hamming error correction requires discrete alphabets and structured linear/coded probes; real-valued continuous sensors under Gaussian noise obey singular-value conditioning instead (Chapter 6). (2) The doubled `[36, 13, 6]_2` bank above is intentionally simple for clarity rather than storage-optimal. (3) If more than $t$ sensors fail simultaneously ($> \lfloor (d_T - 1)/2 \rfloor$), nearest-codeword decoding can actively *mis-correct* to the wrong state!

#### Practitioner Checklist & Next Bridge
- **Distinguish recovery ($d_T \ge 1$) from fault tolerance ($d_T \ge 2t + s + 1$).** Budget parity/check measurements explicitly whenever upstream feeds can corrupt.
- **Audit joint intersection $|\bigcap_i S_i|$, never just per-sensor pass rates.**
- *Next:* Now move from discrete bit corruptions to **continuous real-valued noise**: why can an invertible matrix with zero collisions still blow up error by a factor of $15{,}000\times$?

---

## Chapter 6 — Why Some Recoverable Answers Are Practically Unrecoverable
### *Linear Minimax Recovery $\|BA^\dagger\|_2$, SVD Ellipses, Saturated-Core Stable Dilworth, and the $30 \to 35 \to 40$ Cliff*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[EMPIRICAL]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** Your design matrix passes `np.linalg.matrix_rank` with full rank, yet parameter estimates and test predictions swing wildly across minor data perturbations.
> - **Hidden Cause:** Sitting at zero surplus ($n = m$) on *any* target-relevant local cut drives the smallest singular value near zero; for Gaussian probes, squared noise amplification follows $1/\chi^2_{r+1}$, whose expectation is **infinite** at $r = 0$ and $r = 1$.
> - **Core Law (`U.2-L` & Gaussian Surplus Law):** Under bounded noise $\|\eta\|_2 \le \varepsilon$, optimal worst-case target recovery error is **exactly** $\varepsilon\|BA^\dagger\|_2$ (when $\ker A \subseteq \ker B$). Achieving finite expected MSE requires surplus $r \ge 2$ on **every** active private bottleneck.
> - **5-Minute Check:** Compute the target-specific condition number $\kappa(A, \ell) = \|(A^\top)^\dagger \ell\|_2$ (not just rank!) and budget at least $+2$ extra measurements per private bottleneck.

#### Opening Failure & Intuition

Suppose you estimate two unknowns $x = (x_1, x_2)^\top$ from two noisy measurements $y = A_\epsilon x + \eta$ using
$$A_\epsilon = \begin{pmatrix} 1 & 1 \\ 1 & 1 + \epsilon \end{pmatrix}, \qquad \epsilon = 0.001.$$
Is $A_\epsilon$ invertible? **Yes!** Its determinant is $0.001 \neq 0$, its rank is $2$, and Chapter 1's Fiber-Kernel Criterion says $x$ is 100% recoverable. Now actually invert it:
$$A_\epsilon^{-1} = \begin{pmatrix} 1001 & -1000 \\ -1000 & 1000 \end{pmatrix}.$$
A harmless noise $\sigma = 0.01$ blows up into standard deviation `14.14` — a **$2{,}000{,}000\times$ explosion in MSE!**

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

##### 2. The $\chi^2$ Surplus Law & the `30 → 35 → 40` Phase Transition
When $A$ is an $n \times m$ Gaussian matrix with **surplus** $r := n - m \ge 0$, every unit target $\ell \in \mathbb{R}^m$ satisfies the exact inverse-chi-squared law:
$$\kappa(A, \ell)^2 \;\overset{d}{=}\; \frac{1}{\chi^2_{r + 1}}.$$
- **At $r = 0$ (exact square matrix):** $\mathbb{E}[\kappa] = \infty$ (Cauchy-like blowup!).
- **At $r = 1$:** finite mean $\mathbb{E}[\kappa]$, still **infinite expected MSE** $\mathbb{E}[\kappa^2] = \infty$!
- **At $r = 2$:** **first finite expected MSE** $\mathbb{E}[\kappa^2] = 1/(r - 1) = 1$!

In a multi-source system with $k$ measurement families spanning subspaces $W_1, \dots, W_k \subseteq \mathbb{R}^m$ (row counts $b_1, \dots, b_k$) under $s$ adversarial row erasures, any subset $T$ has **private dimensions** $c(T) = \dim W(T^c)^\perp$ completely invisible to all other families. Piling a million rows onto Family A cannot save Family B's private cut! Ensuring finite $p$-th worst-deletion moment across all targets costs the **Stable Dilworth Truncation** budget:
$$N_s^{(p)} = \max_{\text{partitions }\pi} \sum_{T \in \pi}\bigl(c(T) + s + \lfloor p \rfloor\bigr).$$
On our audited 5-family probe bank (`even30.json`, $m = 26, s = 4, c(\{j\}) = 2$):
- **`30` rows (`r_min = 0`):** algebraically identifiable, measured worst-deletion noise amplification **`15,930×`**!
- **`35` rows (`r_min = 1`):** finite mean, still infinite mean-square!
- **`40` rows (`r_min = 2`):** finite mean-square — noise amplification plummeted **$\sim 100\times$** to `91–172`!

<!-- PROOF_START: Saturated-Core Target-Specific Stable Dilworth (Theorem U.5) & Multi-Cut Double Descent -->
For one specific target $\ell \in \mathbb{R}^m$, define the supermodular surplus potential $F_b(S) := b(S) - \dim W(S)$ and let $S_* := \bigcup \{S : F_b(S) = \max_R F_b(R)\}$ be the unique maximal **Saturated Core** ($H_* = W(S_*)$). Then for $\ell \in H_*$, the exact critical moment exponent is:
$$q_*(b; \ell) := 1 + F_b(S_*) - \max_{R \subseteq S_* : \ell \notin W(R)} F_b(R), \qquad \mathbb{E}[\kappa(A, \ell)^p] < \infty \iff p < q_*(b; \ell).$$
**Multi-Cut Double Descent consequence:** A model can have $p = 100{,}004$ parameters on $N = 104$ samples (massively overparameterized globally) and STILL hit an infinite-variance interpolation peak if one target-relevant local cut sits at $(N_2 = 4, p_2 = 4)$! Conversely, "helper" features orthogonal to $\ell$ can lift $q_*$ from $1 \to 2$ by pinning down nuisance coordinates contaminating $\ell$'s rows.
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
*Verified behavior:* At `r = 0`, `max` explodes into $10^5$–$10^7$; by `r = 2`, the blowup vanishes cleanly into finite variance.

#### When This Works — and Where It Breaks
- **Strengths:** Replaces binary "full rank" checks with the exact minimax sensitivity $\|BA^\dagger\|_2$ and tells you *where* to spend extra measurements ($+2$ per private cut).
- **Limitations & Failure Boundaries:** (1) The exact $1/\chi^2_{r+1}$ law assumes isotropic Gaussian measurement rows; heavy-tailed or strongly correlated rows change tail exponents, though the zero-surplus local-cut cliff persists. (2) Ridge regularization trades bias for variance when $\|BA^\dagger\|_2$ is huge — it controls noise amplification but cannot create zero-bias signal in $\ker(A)$.

#### Practitioner Checklist & Next Bridge
- **Inspect target-specific $\kappa(A, \ell) = \|(A^\top)^\dagger \ell\|_2$, never just `matrix_rank(A)`.**
- **Allocate at least $+2$ surplus measurements on every active private bottleneck**, not merely globally.
- *Next:* Measurement design determines what can be recovered. In Part III, we discover that **neural network activation functions are themselves geometric measurement designs** — and classify them with a single structure theorem.


---

## Part II Practice Problems & Worked Solutions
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
You receive the corrupted 7-sensor vector $y = (1, 1, 0, 1, 0, 1, 1)^\top$. Compute the syndrome $s = H y \pmod 2$, pinpoint the corrupted sensor index $j_*$, and recover the unique clean codeword $\hat c$.

**(b)** *(Whiteboard proof, $\le 5$ lines)* Using Theorem 5.1 (`CODE.U1`), prove why a probe bank with target-relevant minimum distance $d_T = 4$ can exactly recover under $(t = 1\text{ corruption},\; s = 1\text{ known erasure})$ AND can *detect* up to $3$ corruptions, yet **cannot** uniquely recover under $t = 2$ unknown corruptions.

**(c)** Over $\mathbb{F}_2$, consider the polynomial $f(X) = X^4 + X^3 + X^2 + X$. Compute the ordinary calculus derivatives $f'(X)$ and $f''(X) \pmod 2$, and then compute all four factorial-free **Hasse derivatives** $D^{[1]}f, D^{[2]}f, D^{[3]}f, D^{[4]}f \pmod 2$ using $D^{[j]}f(X) = \sum_{i=j}^4 \binom{i}{j} a_i X^{i-j} \pmod 2$. Which term vanishes under *all three* of $D^{[1]}, D^{[2]}, D^{[3]}$ and is rescued only by $D^{[4]}$?

<!-- SOLUTION_START: Show Worked Solution (Problem 2.2) -->
**(a) `[7,4,3]_2` Syndrome Decoding:**  
Multiply $H y \pmod 2$ by summing the columns where $y_j = 1$ (columns $1, 2, 4, 6, 7$):
- Row 1 (bit 0): $1 + 0 + 0 + 0 + 1 = 2 \equiv \mathbf{0} \pmod 2$
- Row 2 (bit 1): $0 + 1 + 0 + 1 + 1 = 3 \equiv \mathbf{1} \pmod 2$
- Row 3 (bit 2): $0 + 0 + 1 + 1 + 1 = 3 \equiv \mathbf{1} \pmod 2$

Thus $s = (0, 1, 1)^\top$, which equals $0\cdot 1 + 1\cdot 2 + 1\cdot 4 = \mathbf{6}$ (column 6!). Flipping bit 6 recovers the unique clean codeword **$\hat c = (1, 1, 0, 1, 0, 0, 1)^\top$** (verify: $H \hat c \equiv (0,0,0)^\top \pmod 2$).

**(b) Exact `CODE.U1` Boundary at $d_T = 4$:**  
1. *For $(t=1, s=1)$:* $2t + s + 1 = 2(1) + 1 + 1 = 4 \le d_T$, so deleting the $1$ erased coordinate leaves distance $\ge 3$, keeping all radius-1 corruption balls disjoint (exact recovery).
2. *3-error detection:* Changing $1, 2$, or $3$ coordinates of any valid codeword moves strictly less than $d_T = 4$, so it can never land on a target-distinct valid codeword.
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

**(b) Multi-Cut Surplus Budget (`U.5`):** A 4-family monitoring system has private dimensions $c(\{j\}) = 3$ for each family $j \in \{1, 2, 3, 4\}$ and must survive $s = 2$ adversarial row erasures. Using Stable Dilworth Truncation $N_s^{(p)} = \max_\pi \sum_{T \in \pi}(c(T) + s + \lfloor p \rfloor)$, compute the minimum total rows across the 4 singleton cuts for: (i) algebraic identifiability ($p = 0$), (ii) finite expected error ($p = 1$), and (iii) finite expected MSE ($p = 2$).

<!-- SOLUTION_START: Show Worked Solution (Problem 2.4) -->
**(a) Target-Specific Conditioning & The Orthogonal Helper Miracle:**  
1. Since $A$ is square invertible with $A^{-1} = \frac{1}{\epsilon}\begin{pmatrix} 1+\epsilon & -1 \\ -1 & 1 \end{pmatrix}$ and $(A^\top)^\dagger = A^{-\top}$:
   - For $\ell_1 = e_1$: $A^{-\top} e_1 = \frac{1}{\epsilon}\begin{pmatrix} 1+\epsilon \\ -1 \end{pmatrix} = \begin{pmatrix} 1001 \\ -1000 \end{pmatrix}$, so
     $$\kappa(A, e_1) = \sqrt{1001^2 + 1000^2} \approx \mathbf{1{,}414.92}.$$
   - For $\ell_{\mathrm{sum}} = \frac{1}{\sqrt{2}}(1, 1)^\top$: notice row 1 of $A$ is literally $(1, 1) = \sqrt{2}\,\ell_{\mathrm{sum}}^\top$, so $A^{-\top}\ell_{\mathrm{sum}} = \frac{1}{\sqrt{2}}(1, 0)^\top$ and
     $$\kappa(A, \ell_{\mathrm{sum}}) = \frac{1}{\sqrt{2}} \approx \mathbf{0.7071} \quad (\text{2,000}\times\text{ calmer than }e_1!).$$
     Global $\operatorname{cond}(A) \approx 4{,}002$ describes the worst direction, not your specific target $\ell_{\mathrm{sum}}$!
2. *Appending the orthogonal helper $(0, 1)$:* Compute the normal matrix (letting $\epsilon \to 0$ first, then checking exact $\epsilon = 10^{-3}$):
   $$A_{\mathrm{new}}^\top A_{\mathrm{new}} \approx \begin{pmatrix} 2 & 2 \\ 2 & 3 \end{pmatrix} \;\Longrightarrow\; (A_{\mathrm{new}}^\top A_{\mathrm{new}})^{-1} \approx \frac{1}{2}\begin{pmatrix} 3 & -2 \\ -2 & 2 \end{pmatrix} = \begin{pmatrix} 1.5 & -1 \\ -1 & 1 \end{pmatrix}.$$
   Therefore $\kappa(A_{\mathrm{new}}, e_1) \approx \sqrt{1.5} \approx \mathbf{1.2247}$ (exact at $\epsilon = 10^{-3}$: **`1.2252`**) — a **$1{,}155\times$ reduction** in worst-case recovery error for $x_1$! Physically, rows 1–2 already measured $x_1 + x_2$ cleanly; measuring the "irrelevant" orthogonal nuisance $x_2$ pins down $x_2$ so you simply subtract it from $x_1 + x_2$ without dividing by $\epsilon$.

**(b) Multi-Cut Surplus Budgets:**  
Summing over the 4 disjoint singleton private cuts ($\sum_{j=1}^4 (3 + 2 + r) = 4(5 + r)$):
- Algebraic identifiability ($r = 0$): $4 \times 5 = \mathbf{20}$ rows ($\mathbb{E}[\kappa] = \infty$!).
- Finite expected error ($r = 1$): $4 \times 6 = \mathbf{24}$ rows ($\mathbb{E}[\kappa^2] = \infty$!).
- Finite expected MSE ($r = 2$): $4 \times 7 = \mathbf{28}$ rows (first stable operating point; piling all $+8$ rows into Family 1 alone would leave Families 2–4 stuck at $r = 0$!).
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->
