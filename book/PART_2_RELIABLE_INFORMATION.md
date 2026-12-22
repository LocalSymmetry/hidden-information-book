# Part II · Enough Information Is Not the Same as Reliable Information

A pair of readings can determine the answer exactly and still give a poor prediction. A linear fit may miss an interaction. A faulty sensor may report a different valid pair. Even a small rounding error can matter if the calculation subtracts two nearly equal numbers. Each failure suggests a different change to the measurements.

---

## Chapter 4 · Bits, Surprise, and Invisible Interactions
### *What a regression misses and what a missing column costs*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-4)

Two switches independently take the values $-1$ and $+1$ with equal probability. A light comes on when the switches agree. Write $Y=+1$ for on and $Y=-1$ for off. Then $Y=X_1X_2$. In bit notation, XOR returns 1 for disagreement and 0 for agreement. Encoding each bit $b$ as $(-1)^b$ turns XOR into this product.

Suppose the log keeps only the sum $Z=X_1+X_2$. Can you tell whether the light was on? Could a least-squares line predict $Y$ from $Z$?

Group the four switch settings by the value in the log. If both answers occur equally often in a group, one bit of uncertainty remains. If the group has just one answer, none remains. The average over the four settings is the **conditional entropy** of the answer given the log. Compare it with $R^2$, the fraction of the variance explained by a least-squares fit with an intercept.

<!-- FIG:parity_readers -->

To see why the sum suffices, use $X_1^2=X_2^2=1$ to obtain
$$Z^2=X_1^2+2X_1X_2+X_2^2=2+2Y,\qquad Y=Z^2/2-1.$$
A line would have to pass through $(-2,1)$, $(0,-1)$ and $(2,1)$. In fact its best slope is zero. Since $Y$ has mean zero, the two covariances are
$$\mathbb E[X_1Y]=\mathbb E[X_2]=0,\qquad \mathbb E[X_2Y]=\mathbb E[X_1]=0.$$
Adding the two columns, or taking any other linear combination, gives zero covariance with $Y$. Even a least-squares fit to both original columns predicts zero on all four rows. A logistic regression on either switch alone also gives every setting the same score. Compare a randomly chosen setting with the light on and one with the light off. The area under the ROC curve measures how often the first scores higher, with half credit for ties. Here every pair ties, giving $1/2$.

#### Which column would improve the fit?

Write down a column for every product of distinct switches. Include the empty product, which equals 1.

| Setting | $1$ | $X_1$ | $X_2$ | $X_1X_2$ |
|---:|---:|---:|---:|---:|
| 1 | $+1$ | $-1$ | $-1$ | $+1$ |
| 2 | $+1$ | $-1$ | $+1$ | $-1$ |
| 3 | $+1$ | $+1$ | $-1$ | $-1$ |
| 4 | $+1$ | $+1$ | $+1$ | $+1$ |

Multiply any two **distinct** columns row by row. Two entries are positive and two negative, so the average is zero. Each product column has mean square 1. These four columns form the **Walsh basis** [on two signs](https://arxiv.org/pdf/2105.10386#page=23), with inner product $\langle f,g\rangle=\mathbb E[fg]$. The last column alone explains the entire response. Its product with $Y$ is 1 in every row.

For $d$ independent fair signs, put $\chi_S(X)=\prod_{i\in S}X_i$ for each subset of positions. In $\chi_S\chi_T$, the repeated factors square to 1. If $S\ne T$, at least one independent sign remains to make the expectation zero. There are $2^d$ orthonormal columns and $2^d$ possible inputs, so the columns span every real-valued response on the cube. Its coefficients and expansion are
$$\widehat g(S)=\mathbb E[g(X)\chi_S(X)],\qquad g(X)=\sum_S\widehat g(S)\chi_S(X).$$
By orthogonality, dropping columns from this sum costs the sum of their squared coefficients in mean squared error. This is a useful way to measure a missing interaction. Problem 2.1 does it for a light that requires both switches to be up.

A change in the sampling law can change the conclusion. Keep $X_1$ fair and independent, but let $X_2=+1$ three times out of four. What slope would the regression on $X_1$ alone give now?

<!-- PROOF_START: Work out the slope -->
The slope is $\mathbb E[X_1Y]/\mathbb E[X_1^2]=\mathbb E[X_2]=1/2$. The wiring did not change. The extra weight on $X_2=+1$ makes the light follow the first switch more often.

In fact the original products can be mutually orthogonal only under the uniform law. If they are orthogonal, every nonconstant product has zero mean because the constant is one of the columns. For any fixed setting $y$, the product below is 1 at $X=y$ and 0 elsewhere. Expanding it leaves only the constant term after averaging,
$$\Pr(X=y)=\mathbb E\!\left[\prod_{i=1}^d\frac{1+y_iX_i}{2}\right]=2^{-d}.$$
For independent, nonconstant biased signs, centering each sign and dividing by its standard deviation before forming the products restores orthonormality. Dependence can require a different basis.
<!-- PROOF_END -->

Listing all $2^d$ products soon becomes expensive. Sometimes a single symmetry rules out a whole class of measurements. Reverse every sign. Then
$$\chi_S(-X)=(-1)^{|S|}\chi_S(X).$$
On the uniform cube, $X_1X_2X_3$ changes sign while an even function of $w^\top X$ stays fixed, so their products cancel in pairs. A linear function of $X$ also has zero inner product with this triple by the Walsh calculation. Thus every feature $\phi(w^\top X)$ with $\phi(t)=at+g(t)$ and $g$ even misses the triple in a linear fit. Chapter 7 shows why that includes a single hidden layer of ReLU, SiLU or GELU units with zero bias.

#### The cost of a missing switch

The sum kept enough information for the light but lost the distinction between $(-1,+1)$ and $(+1,-1)$. Now suppose the goal is to reconstruct the entire record. Put three equally likely records in a file, `00`, `10` and `01`. Hide the first column. If the second column says `1`, there is just one possibility. If it says `0`, the two remaining possibilities are equally likely.

How many yes-or-no questions could identify one of $N$ possibilities? With $b$ questions there are at most $2^b$ answer sequences, even when an answer determines the next question. Thus $b\ge\log_2 N$. For unrestricted questions we can attain $\lceil\log_2 N\rceil$ by numbering the possibilities and asking for one binary digit at a time. If the allowed questions are fixed in advance, can we still attain that bound? [Figure 8.3](https://localsymmetry.github.io/hidden-information-book/ch08.html#fig-activation_atlas) gives you five questions to choose from.

Hartley information counts possibilities on a logarithmic scale. The worst surviving reading here leaves $\log_2 2=1$ bit of uncertainty. Shannon entropy weights readings by how often they occur. The ambiguous reading occurs two times out of three, so the average uncertainty is $2/3$ bit.

To allow unequal probabilities, define the surprisal of an event of probability $p>0$ as $-\log_2p$ bits. Halving $p$ adds one bit. Given a reading $W=w$, average these surprises under the conditional distribution of $X$. Averaging again over the readings gives the conditional Shannon entropy
$$H_{\mathrm{Sh}}(X\mid W)=-\sum_{x,w}P(x,w)\log_2 P(x\mid w),$$
where the sum uses only pairs of positive probability. For a uniform conditional distribution on $N$ possibilities, every surprise in that group equals $\log_2 N$.

Let $X$ have finite support $\mathcal A$ and let $M_1,\ldots,M_k$ be deterministic sensors of $X$. Write $M_{-T}$ for the readings left after losing sensors in $T$. Two measures of the private bits of that group are
$$c_{\mathrm{disc}}(T)=\log_2\max_w\bigl|\{x\in\mathcal A:M_{-T}(x)=w\}\bigr|,\qquad c_H(T)=H_{\mathrm{Sh}}(X\mid M_{-T}).$$
Both quantities measure **remaining uncertainty**. To measure just the increase caused by the loss, subtract the corresponding value at $T=\varnothing$. The maximum in the first expression is the convention in [Nair’s equation (10)](https://arxiv.org/pdf/1112.3471#page=3).

#### Two ways to count a loss

If losing one sensor leaves a second sensor as the only copy of some information, losing that second sensor now costs more. The inequality that expresses these increasing costs for all sets $A,C$ is called **supermodularity**. It requires
$$c(A\cup C)+c(A\cap C)\ \ge\ c(A)+c(C).$$
For the three records above, losing either column alone costs one bit in the worst case. Losing both leaves just three records, so the left side for the two singleton sets is $\log_2 3+0<1+1$. The two worst cases cannot be multiplied together. Among the four pairs of bits, `11` never occurs.

The Shannon calculation gives $\log_2 3+0>2/3+2/3$. In fact $c_H$ is supermodular for every distribution on the records, even if every reader also has the same side information $B$. This follows from the [submodularity of joint entropy](https://doi.org/10.1016/s0019-9958%2878%2991063-x) applied to the surviving sensors.

<!-- PROOF_START: Why the Shannon inequality holds -->
Write $H$ for Shannon entropy in this proof. Compute the joint entropy of the record and the surviving readings in either order, conditional on $B$. Once $X$ is given, the readings are fixed. The chain rule therefore gives
$$c_H(T)=H(X\mid B,M_{-T})=H(X\mid B)-H(M_{-T}\mid B).$$
Let $U$ be the sensors in $A\setminus C$, $V$ those in $C\setminus A$, and $W$ the side information and all sensors outside $A\cup C$. Substituting in the inequality, the left side minus the right becomes
$$H(U\mid W)+H(V\mid W)-H(U,V\mid W)=H(U\mid W)-H(U\mid V,W)\ge 0.$$
Knowing $V$ reduces uncertainty on average. For each fixed $W$, the distribution before seeing $V$ is a mixture of the distributions after seeing it. Entropy is concave because $-p\log_2p$ is concave, so the entropy of this mixture is at least the average of the component entropies.
<!-- PROOF_END -->

Our `SCHEMA-CYCLE-01` experiment sampled 200 supports of size 3 through 15 from the 16 four-bit records. Every sample gave a violation for the largest-fiber count. None gave a violation beyond $10^{-10}$ for Shannon entropy. The argument using the chain rule applies to any distribution on a finite support.

**What if we only want the light?** Return to the two fair switches and use $H_{\mathrm{Sh}}(Y\mid M_{-T})$ in place of $H_{\mathrm{Sh}}(X\mid M_{-T})$, with $M_i=X_i$. Does the inequality survive?

<!-- PROOF_START: Count the missing bits of the light -->
With both switches visible the answer is fixed. Hide either one and the answer costs a full bit. Hide both and it still costs just one bit. The proposed inequality would require $1+0\ge 1+1$. The proof for the full record used the fact that the record determines every sensor. The state of the light leaves two switch settings possible.
<!-- PROOF_END -->

When we care only about the light, a third sensor could report $X_1X_2$. That also lets us spot a single faulty reading, since the three signs should multiply to $+1$. If the product comes back negative, can we tell which sensor failed?

#### Sources and contributions for Chapter 4

**What we contribute.** The chapter compares the cost of a missing sensor under two measures of uncertainty, first on three records and then on samples of four-bit records. The switch diagram shows how a reading can determine an answer while a linear fit explains none of its variance.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| Switches | [Walsh characters and orthogonality](https://arxiv.org/pdf/2105.10386#page=23) | A light fully predicted by the product and missed by either main effect |
| Worst case | [Conditional order-zero entropy](https://arxiv.org/pdf/1112.3471#page=3) | Three equally likely records violate the proposed inequality for lost sensors |
| Average | [Shannon’s chain rule](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf#page=12) and [Fujishige’s entropy inequality](https://doi.org/10.1016/s0019-9958%2878%2991063-x) | Verify the inequality for a whole record and break it for the light alone |

[Derivations and checks for Chapter 4](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/04.md)

##### Earlier and related work

- [Tishby, Pereira and Bialek (1999), The Information Bottleneck Method](https://arxiv.org/abs/physics/0004057). They trade the information a description retains about the input against the information it preserves about a target. [Tishby and Zaslavsky (2015)](https://arxiv.org/abs/1503.02406) apply this idea to deep networks. Both quantities depend on a probability law. The bank’s exact test asks whether even one admissible pair can disagree.
- [Ralph V. L. Hartley (1928), Transmission of Information](https://onlinelibrary.wiley.com/doi/10.1002/j.1538-7305.1928.tb01236.x). The logarithm of a count of possibilities. Maximizing over surviving sensor readings is an additional conditional convention.
- [Girish N. Nair (2013), A Nonstochastic Information Theory for Communication and State Estimation](https://arxiv.org/abs/1112.3471). Equation (10) gives the worst-case conditional order-zero entropy, crediting Shingin and Ohta [8]. On a finite support it is the log of the largest fiber.
- [Claude E. Shannon (1948), A Mathematical Theory of Communication](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf). Part I defines entropy and conditional entropy and derives the chain rule. Problem 2.1(a) averages over the retained reading.
- [Satoru Fujishige (1978), Polymatroidal dependence structure of a set of random variables](https://doi.org/10.1016/s0019-9958%2878%2991063-x). Joint entropy is submodular as a function of the set of variables. Conditioning on common side information preserves that inequality. Subtracting the entropy of the retained sensors gives the lost-set inequality here.
- [Joseph L. Walsh (1923), A Closed Set of Normal Orthogonal Functions](https://www.maths.ed.ac.uk/~v1ranick/papers/walsh.pdf). Historical source for the Walsh system on the interval. The finite sign-cube formulation uses products of coordinate signs.
- [Ryan O’Donnell (2014, revised 2021), Analysis of Boolean Functions](https://arxiv.org/abs/2105.10386). Chapter 1 gives the parity basis, Fourier inversion and Parseval’s identity under the uniform measure. These are the tools used in Problem 2.1(b).

##### Project records

- [LocalSymmetry / Gnomon (2026), Signal theory laboratory results](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_signal_lab.json). SCHEMA-CYCLE-01 records the three-state example and the 200 sampled supports. The companion [lab script](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/signal_data_lab.py#L425-L437) specifies the generator and tolerance.

---

## Chapter 5 · Can You Trust Your Measurements?
### *Detecting faults, correcting them and checking agreement across sensors*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-5)

The three sensors from Chapter 4 report the two switches and their product. They should always multiply to $+1$. One day they read $(+1,+1,-1)$. Exactly one sign is wrong.

Which one? Flip the last sign and you get $(+1,+1,+1)$, a valid record with the light on. Flip the first and you get $(-1,+1,-1)$, a valid record with the light off. The check detects the fault. Correcting it requires enough information to tell these two explanations apart.

Suppose instead that each sensor reports the light. Encode on as 1 and off as 0. Compare two copies with three.

<!-- FIG:fig03_codes_svd -->

The distinction also matters for ordinary linear measurements. The states $(1,0)$ and $(0,1)$ cast the same shadow under the projection $x_1+x_2$. Adding the reading $x_1-x_2$ separates them. But changing that second reading from $+1$ to $-1$ turns the first state's report into the second state's report. Both solve the equations exactly.

#### Separation between conflicting answers

A measurement bank $F$ sends each state $x\in\mathcal A$ to a word of $n$ readings in an alphabet $\Sigma$. Call $F(x)$ a **codeword**. Its Hamming distance from another word counts the positions where they differ, regardless of the size of each difference. To recover a target $T(x)$, the distance that matters is
$$d_T=\min_{T(x)\ne T(x')} d_H\bigl(F(x),F(x')\bigr).$$
Use $d_T=+\infty$ for a constant target. Distance zero means that two different answers already share a reading before any fault occurs.

[Lenz and colleagues](https://arxiv.org/pdf/2102.03094#page=3) require separation only when the answers differ. To handle a marked erasure, cross out that position before measuring the distance.

> **Theorem 5.1 (Recovering a target after errors and erasures, `CODE.U1`).**
> Suppose at most $s$ readings are missing and their positions are known. Up to $t$ of the remaining readings may be changed arbitrarily, at unknown positions. A decoder can always recover $T(x)$ if and only if
> $$d_T\ge 2t+s+1.$$

*Proof.* Erasing $s$ positions can reduce any distance by at most $s$. If the stated inequality holds, words for different answers are still more than $2t$ positions apart. No received word can be within $t$ changes of both, by the triangle inequality.

Conversely, suppose two different answers have words at distance $d_T\le 2t+s$. Erase up to $s$ of their differing positions. Split the remaining differences into two groups of at most $t$ each. Copy the first word on one group and the second word on the other. Keep their common readings everywhere else. Either answer could have produced the result. $\square$

A missing position costs one unit of distance because both explanations discard the same position. A wrong reading costs two because each explanation can blame a different position.

#### Which bit gets protection?

Two bits $a,b$ generate four readings $F(a,b)=(a,a,a,b)$. The words are `0000`, `0001`, `1110` and `1111`. Here are three jobs the same bank might do.

| Required answer | Closest conflicting pair | $d_T$ | Can it correct one error? |
|---|---|---:|---|
| $a$ | `0000` and `1110` | 3 | Yes, by a majority of the first three |
| $b$ | `0000` and `0001` | 1 | No |
| $(a,b)$ | `0000` and `0001` | 1 | No |

Suppose one position is erased and one remaining reading may be wrong. Can you infer $a$ from `0?11`?

<!-- PROOF_START: Find the two explanations -->
Both `0001` and `1111` fit. In the first case the third reading changed. In the second case the first reading changed. With $s=t=1$ the theorem requires distance 4. A fourth copy of $a$ supplies it.
<!-- PROOF_END -->

#### Thirteen bits and five checks

Tripling every bit of a 13-bit message would take 39 readings. A **parity check** lets one extra reading help with several bits. Arithmetic is modulo two, so a check passes if an even number of the selected bits are 1.

Choose a matrix $P_{\mathrm{check}}$ whose 18 columns are the five-bit binary labels of positions 1 through 18, with the low bit first. Require every valid column vector $c$ to satisfy $P_{\mathrm{check}}c=0$. The columns numbered $1,2,4,8,16$ form the identity. Fill the other 13 positions with any message, then fill these five positions to make the checks pass.

The list of check results for a received word $y$ is the **syndrome** $P_{\mathrm{check}}y$. A single flip at position $j$ adds precisely column $j$ to the zero syndrome. Every column is different and none is zero, so the syndrome identifies the position. For example, $(0,1,1,0,0)^\top$ means $2+4=6$.

No change in one or two positions can preserve all the checks. Changing positions 1, 2 and 3 together can, since their three labels sum to zero modulo two. Thus the minimum distance is exactly 3. The notation $[18,13,3]_2$ records length, number of message bits and minimum distance, with subscript 2 for the binary alphabet. This is a shortened Hamming code.

**Could four extra bits do it?** For 17 readings each message would need 18 possible reports, counting the clean report and one flip at each position. Those sets must be disjoint. But $2^{13}\cdot18>2^{17}$, so even a nonlinear binary encoder cannot fit them all.

#### Check the decoder on every allowed error

For two errors, Theorem 5.1 requires distance at least 5. One simple way to reach it is to store the whole 18-bit word twice. This doubles the distance to 6. The decoder checks the first half and compares the two halves bit by bit. This construction demonstrates recovery without trying to minimize storage.

The lab first checks the two real projections. In the binary calculation, words are rows, so `P_check` holds the transpose of the check matrix. For any valid word $c$ and error pattern $e$ the syndrome is $P_{\mathrm{check}}(c+e)=P_{\mathrm{check}}e$. This lets us test every allowed pattern using one word.

```python
import numpy as np

# Compare one projection with two.
x, y = np.array([1, 0]), np.array([0, 1])
P = np.array([[1, 1], [1, -1]])
assert P[0] @ x == P[0] @ y and np.linalg.norm(P @ (x - y)) > 0

# The second bank checks the first half and compares the two halves.
P_check = (np.arange(1, 19)[:, None] >> np.arange(5)) & 1
I18 = np.eye(18, dtype=int)
P_check2 = np.block([[P_check, I18], [0 * P_check, I18]])

for A, t in [(P_check, 1), (P_check2, 2)]:
    n = len(A)
    E = np.eye(n + 1, n, dtype=int)  # Single flips, then no flip
    if t == 2:
        i, j = np.triu_indices(n, 1)
        E = np.vstack([E, E[i] ^ E[j]])  # Every pair of flips
    table = {s.tobytes(): e for s, e in zip(E @ A % 2, E)}
    assert len(table) == len(E)  # Each pattern has its own syndrome.
    word = np.tile([1, 1, 1] + 15 * [0], n // 18)
    assert np.all(word @ A % 2 == 0)
    corrupted = word ^ E
    recovered = corrupted ^ np.stack([table[s.tobytes()] for s in corrupted @ A % 2])
    assert np.all(recovered == word)
    print(f"n={n:2d} probes | corrects t={t} errors | exhaustively verified {len(E)} patterns")
```

The program finds 19 distinct syndromes for zero or one error in 18 positions. For 36 positions it finds $1+36+\binom{36}{2}=667$ for zero, one or two errors. Outside the promised range, a syndrome can point to a valid but wrong word. Problem 2.3 gives an example.

Our `Signs.lean` proves one-error recovery for a related 18-reading bank of signed queries. It uses the label 28 in place of 15, which makes the all-ones word valid. This distinction matters if you compare the query masks with the columns used here. `Recovery.lean` proves a deletion argument for full-state recovery. The proof of Theorem 5.1 also covers nonlinear banks, arbitrary alphabets and targets that can assign the same answer to several states.

#### The records that pass every check

Suppose two sensors each agree with a reference on nine of ten records. Their reports could look like either row below.

| Records missed by A | Records missed by B | Records passing both |
|---|---|---:|
| 10 | 10 | 9 |
| 10 | 1 | 8 |

Knowing which records failed matters. Ten sensors that miss ten different records leave no record that passes all ten checks, although every sensor scores 90%.

Let $S_i$ contain the records passed by sensor $i$ out of $n$ records. A record fails the joint test if it belongs to the union of the failure sets. Counting those failures separately gives the bound `CODE.U2-A`,
$$\left|\bigcap_{i=1}^m S_i\right|\ge\max\left\{0,\ n-\sum_{i=1}^m(n-|S_i|)\right\}.$$
It is sharp. Place failures on fresh records until all failures are assigned or every record has failed at least once. In the latter case, any remaining failures can overlap. No assumptions about independence are needed.

Sometimes a test examines a random combination $u_0+\gamma u_1$ of two tables. For example, it might check the distance to a table of low-degree polynomial values, as in a Reed–Solomon code. A **proximity gap** bounds the chance of passing when the tables lack a common structured explanation on enough of the same positions. To interpret such a claim, we need the code, the distribution of $\gamma$, the acceptance rule and the probability bound. The intersection count above alone gives no such probability.

#### Polynomial values and multiplicities

Over the two-element field $\mathbb F_2$, the polynomials $X$ and $X^2$ give the same values at both available inputs, 0 and 1. To distinguish formal polynomials one can also record coefficients after a shift. The binomial theorem gives, for $f(X)=\sum_{i=0}^n a_i X^i$,
$$f(X+T)=\sum_{j=0}^n D^{[j]}f(X)\,T^j,\qquad D^{[j]}f(X)=\sum_{i=j}^n\binom ij a_i X^{i-j}.$$
The coefficient $D^{[j]}f$ is the order-$j$ [Hasse derivative](https://www.ias.edu/sites/default/files/math/csdm/10-11/skopparty_high_rate_codes_2ith_sublinear_time_decoding.pdf#page=5) (`CODE.U3-A`). Over the reals it equals $f^{(j)}/j!$. In arithmetic modulo two, division by $2!$ is impossible, but the binomial expansion still gives
$$(X+T)^2=X^2+T^2\pmod 2.$$

| Polynomial | Values at 0 and 1 | First derivative | Second ordinary derivative | Coefficient of $T^2$ |
|---|---|---|---|---|
| $X$ | 0, 1 | 1 | 0 | 0 |
| $X^2$ | 0, 1 | 0 | 0 | 1 |

The first derivative already distinguishes these two polynomials. The last column explains why a second derivative taken in the usual way loses the quadratic coefficient. Even the zero polynomial has the same ordinary derivatives of every positive order as $X^2$.

<!-- PROOF_START: How a list of coefficients records multiplicity -->
At a point $a$, expand $f(a+T)$. The first $r$ coefficients, starting at order zero, vanish exactly when $T^r$ divides $f(a+T)$. Replacing $T$ by $X-a$ shows that $(X-a)^r$ divides $f(X)$. This is what it means for $a$ to be a root of multiplicity at least $r$. The list of coefficients through order $r-1$ is sometimes called a jet. This calculation by itself gives no probability bound for a randomized test.
<!-- PROOF_END -->

Hamming distance charges the same amount for a reading off by a millionth and one off by a thousand. If a sensor specification instead gives the size of the possible error, we can ask how much the answer changes for each unit of that error.

#### Sources and contributions for Chapter 5

**What we contribute.** We apply the distance criterion to a sensor bank and count how many records pass every check. We give a signed-query implementation and compare the short bank with the doubled one.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [5.1](#theorem-5-1) | [Function-correcting distance](https://arxiv.org/pdf/2102.03094#page=3) and [Hamming separation](https://zoo.cs.yale.edu/classes/cs323/doc/Hamming.pdf#page=9) | Allow missing positions, an arbitrary alphabet and reports that omit the input |
| Binary banks | [Parity checks](https://zoo.cs.yale.edu/classes/cs323/doc/Hamming.pdf#page=9) | Test all 19 and 667 allowed patterns and compare the signed-query variant |
| Joint checks | [Fréchet bounds](https://www.impan.pl/en/publishing-house/journals-and-series/fundamenta-mathematicae/all/25/0/93246/generalisation-du-theoreme-des-probabilites-totales) and [Hasse derivatives](https://www.ias.edu/sites/default/files/math/csdm/10-11/skopparty_high_rate_codes_2ith_sublinear_time_decoding.pdf#page=5) | Count records that pass together and distinguish two binary polynomials |

[Derivations and checks for Chapter 5](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/05.md)

##### Earlier and related work

- [Richard W. Hamming (1950), Error Detecting and Error Correcting Codes](https://zoo.cs.yale.edu/classes/cs323/doc/Hamming.pdf). Minimum distance, parity checks and single-error correction. The lab selects 18 columns of a binary Hamming check matrix and repeats each codeword for its 36-symbol example.
- [Andreas Lenz, Rawad Bitar, Antonia Wachter-Zeh and Eitan Yaakobi (2021 preprint, 2023 journal), Function-Correcting Codes](https://arxiv.org/abs/2102.03094). Definition 1 already requires distance at least 2t + 1 only between inputs with different function values in a systematic binary code. Theorem 5.1 allows a general measurement map and adds the usual erasure argument.
- [Maurice Fréchet (1935), Généralisation du théorème des probabilités totales](https://www.impan.pl/en/publishing-house/journals-and-series/fundamenta-mathematicae/all/25/0/93246/generalisation-du-theoreme-des-probabilites-totales). Classical bounds on joint events given their marginals. CODE.U2-A follows immediately from Boole’s union bound on the complements and the trivial lower bound zero.
- [Irving S. Reed and Gustave Solomon (1960), Polynomial Codes Over Certain Finite Fields](https://epubs.siam.org/doi/abs/10.1137/0108018). Source of the polynomial evaluation code in the example. A randomized test needs its own probability bound.
- [Swastik Kopparty, Shubhangi Saraf and Sergey Yekhanin (2011), High-Rate Codes with Sublinear-Time Decoding](https://www.ias.edu/sites/default/files/math/csdm/10-11/skopparty_high_rate_codes_2ith_sublinear_time_decoding.pdf). Section 3, Definition 5 gives the Hasse derivative by coefficient extraction in a formal shift. Problem 2.2(c) uses the univariate version in characteristic two.

##### Project records

- [LocalSymmetry / Gnomon (2026), Signs.lean](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/nonlinear-kernels/Signs.lean). Theorems `systematic`, `decode`, `unique` and `query_columns` treat our 13-bit single-mode message and 18 signed queries. Theorem `length_bound` checks the counting bound for shorter words. The doubled bank is a separate example.
- [LocalSymmetry / Gnomon (2026), Recovery.lean](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/Recovery.lean). IWSP.deletion_iff_unique and four_iff_two connect deletion injectivity to full-state uniqueness. The proof in the chapter applies the argument to target-distinct pairs and also allows known erasures.

---

## Chapter 6 · Why Some Recoverable Answers Are Practically Unrecoverable
### *Noise in a particular answer and the value of an extra measurement*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]`

[Sources and contributions](#sources-and-contributions-for-chapter-6)

Two meters read 3.000 and 3.002. The first reports $x_1+x_2$. The second adds a thousandth of $x_2$ to that sum. Taking the readings at face value gives $x_2=2$. If the last digit of the second reading changes by one, the estimate changes by a whole unit.

Write $y=A_\epsilon x+\eta$, where $\epsilon$ is the gap between the meters and $\eta$ is the error in the readings. The matrix and its inverse at $\epsilon=0.001$ are
$$A_\epsilon=\begin{pmatrix}1&1\\1&1+\epsilon\end{pmatrix},\qquad A_{0.001}^{-1}=\begin{pmatrix}1001&-1000\\-1000&1000\end{pmatrix}.$$
The determinant of $A_\epsilon$ is $\epsilon$. Any nonzero gap gives a unique noiseless solution, but the two answers below respond quite differently to noise.

| Desired quantity | Estimate from the readings $y$ | Error |
|---|---|---|
| $x_1+x_2$ | $y_1$ | $\eta_1$ |
| $x_2$ | $(y_2-y_1)/\epsilon$ | $(\eta_2-\eta_1)/\epsilon$ |

With independent centered errors of standard deviation 0.01 in each meter, the standard deviation of the error in $x_2$ is $0.01\sqrt{2}/0.001\approx14.14$. Its mean squared error is two million times the variance of one reading.

Now change the noise specification. Give the **whole error vector** a length of 0.01 and allow it to point in any direction. Predict which direction will do the most damage to the estimate of $x_2$.

<!-- EXPLORE:noise -->

The largest difference $|\eta_2-\eta_1|$ is $0.01\sqrt{2}$, by Cauchy–Schwarz. The same number 14.14 now measures a worst-case error. In the first calculation the variance of a weighted sum of independent errors uses the sum of the squared weights. In the second, the error is greatest when the noise points along the vector of weights.

#### Could another decoder do better?

[Optimal recovery](https://arxiv.org/pdf/2111.02601#page=2) asks for a decoder with the smallest worst error. Here the state can be arbitrarily large. Only its measurement error has a fixed budget.

Take $n$ readings of $m$ unknowns. The matrix $A$ has size $n\times m$ and the required answer is $Bx$. A decoder $D$ sees $z=Ax+\eta$. For each decoder, take the supremum of its error over all states and all errors of length at most $\delta$. The **minimax error** is the infimum of those worst cases over all decoders.
$$R_\delta^\star=\inf_D\sup_{x\in\mathbb R^m,\,\|\eta\|_2\le\delta}\|D(Ax+\eta)-Bx\|_2.$$

> **Theorem 6.1 (Linear target recovery, `U.2-L`).**
> For a linear measurement and a linear target, the minimax error over all decoders, including nonlinear ones, is
> $$R_\delta^\star=\begin{cases}\delta\|BA^\dagger\|_2,&\ker A\subseteq\ker B,\\+\infty,&\text{otherwise}.\end{cases}$$
> Here $A^\dagger$ is the Moore–Penrose pseudoinverse and the matrix norm is the largest singular value.

*Proof.* If a vector $v$ lies in the nullspace of $A$ but $Bv\ne0$, the two states $\pm tv$ give identical readings with no noise. Their answers get arbitrarily far apart as $t$ grows.

Otherwise $x-A^\dagger Ax$ lies in $\ker A$ and hence in $\ker B$. Thus $BA^\dagger A=B$. The decoder $D(z)=BA^\dagger z$ has error $BA^\dagger\eta$, of norm at most $\delta\|BA^\dagger\|_2$.

To see why this bound is best possible, choose a unit vector $u$ attaining $\|BA^\dagger u\|_2=\|BA^\dagger\|_2$. Consider two states and two errors,
$$x_\pm=\pm\delta A^\dagger u,\qquad \eta_\pm=\mp\delta AA^\dagger u.$$
The errors are allowed because $AA^\dagger$ is an orthogonal projection. Both readings are zero. The two answers are $2\delta\|BA^\dagger\|_2$ apart, so the larger of the two errors must be at least half this distance (Theorem 1.1). $\square$

#### Singular values seen by the target

For a single target $\ell^\top x$, a weighted sum $u^\top z$ is exact without noise precisely when $A^\top u=\ell$. Its maximum error under the noise bound is $\delta\|u\|_2$. The smallest possible amplification is
$$\kappa(A,\ell)=\inf_{A^\top u=\ell}\|u\|_2=\begin{cases}\|(A^\top)^\dagger\ell\|_2,&\ell\in\operatorname{row}(A),\\+\infty,&\text{otherwise}.\end{cases}$$
Test the row space first. With $A=(1\ \ 0)$ and $\ell=(0,1)^\top$, the pseudoinverse alone returns a vector of norm zero, even though $x_2$ could take any value.

In the singular value decomposition $A=U\Sigma V^\top$, let $v_i$ be the right singular vector for a positive singular value $\sigma_i$. For a recoverable target, the pseudoinverse divides each component by the corresponding $\sigma_i$. Squaring and adding gives
$$\kappa(A,\ell)^2=\sum_{\sigma_i>0}\frac{(v_i^\top\ell)^2}{\sigma_i^2}.$$
For a unit target, the squared projections sum to 1. If $A$ has full column rank, the largest possible amplification is $1/\sigma_{\min}(A)$, attained by taking $\ell$ along a right singular vector for that smallest singular value.

For example, $A=\operatorname{diag}(2,0.2)$ maps the unit circle to an ellipse with semiaxes 2 and 0.2. Its condition number is 10. The amplification is $1/2$ for $x_1$ and $5$ for $x_2$. What is it for $(x_1+x_2)/\sqrt2$?

<!-- PROOF_START: Combine the two directions -->
Each squared projection is $1/2$. The amplification is $\sqrt{(0.5^2+5^2)/2}\approx3.55$. A small singular value matters in proportion to the target's component in that direction.
<!-- PROOF_END -->

Ridge regression replaces $1/\sigma_i$ by $\sigma_i/(\sigma_i^2+\lambda)$ for $\lambda>0$. It reduces amplification at the cost of shrinking even noiseless signals. With unrestricted states, any nonzero bias along a direction can be scaled up without bound. To justify that trade one needs a size restriction or a distribution for the states.

#### Two extra rows and a finite mean

Suppose the rows themselves are random. Draw an $n\times m$ matrix $A$ with independent standard normal entries and set $r=n-m\ge0$. Choose a fixed unit target $\ell$ before seeing the matrix. Among linear unbiased estimates, the one with the smallest coefficient norm has conditional mean squared error $\kappa^2$ when reading errors are centered, independent of the design and have identity covariance.

To calculate this norm, rotate the coordinates so that $\ell=e_1$. Standard Gaussian rows have the same law after rotation. Write $a$ for the first column of $A$, and project it perpendicular to the other columns to get $a_\perp$. An exact linear estimate of $x_1$ needs weights orthogonal to every other column and must satisfy $u^\top a=1$. On that perpendicular space $u^\top a=u^\top a_\perp$, so the shortest choice is
$$u=\frac{a_\perp}{\|a_\perp\|_2^2},\qquad \kappa^2=\frac1{\|a_\perp\|_2^2}.$$
The other $m-1$ columns span $m-1$ dimensions almost surely. Conditional on them, the remaining $r+1$ components of $a$ in an orthonormal basis are independent standard normals. The sum of their squares has a chi-square distribution. Thus
$$\kappa(A,\ell)^2\ \overset{d}{=}\ \frac1{\chi^2_{r+1}}.$$
This is the projection argument behind the [inverse Wishart calculation](https://arxiv.org/pdf/1903.07571#page=5).

| Surplus $r$ | Mean amplification $\mathbb E[\kappa]$ | Mean squared amplification $\mathbb E[\kappa^2]$ |
|---:|---:|---:|
| 0 | Infinite | Infinite |
| 1 | Finite | Infinite |
| 2 | Finite | 1 |
| $r>2$ | Finite | $1/(r-1)$ |

<!-- PROOF_START: Which moments exist? -->
For $\nu=r+1$, the density of the sum of squares is proportional to $z^{\nu/2-1}e^{-z/2}$ on $z>0$. To average $\kappa^p$, multiply by $z^{-p/2}$. The exponential controls the integral at infinity. Near zero the power is $(\nu-p)/2-1$, which must exceed $-1$ for the integral to converge. Thus $\mathbb E[\kappa^p]$ is finite precisely for $p<r+1$ when $p>0$.

For $\nu>2$, integration by parts gives
$$\int_0^\infty z^{\nu/2-1}e^{-z/2}\,dz=(\nu-2)\int_0^\infty z^{\nu/2-2}e^{-z/2}\,dz.$$
The ratio of the second integral to the first is $\mathbb E[\kappa^2]=1/(\nu-2)$.
<!-- PROOF_END -->

The following experiment repeats the fit for 4,000 independent designs at each surplus. Compare the median with the maximum.

```python
import numpy as np

rng = np.random.default_rng(42)
m = 10
ell = np.zeros(m)
ell[0] = 1.0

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

With this seed the largest $\kappa^2$ is about $2.27\times10^8$ at $r=0$ and $104.4$ at $r=2$. Even the second case has an infinite variance for $\kappa^2$, because a fourth moment of $\kappa$ would require $r+1>4$. A sample maximum alone cannot establish that a moment is finite.

#### Sensors with different fields of view

One family of sensors can measure any combination of $x_1,x_2$. Another can measure any combination of $x_2,x_3$. Suppose all rows are independent Gaussian draws with positive variance in every direction of their allowed planes. Five readings leave two extra rows for three unknowns. Can they give a finite mean squared amplification for every direction?

Imagine assigning two rows to the first family and three to the second. If $x_2$ and $x_3$ were known, only those first two rows would say anything about $x_1$. For standard normal coefficients, that is a one-dimensional problem with just one surplus row. Even with this extra knowledge, its expected squared amplification is infinite. Reversing the allocation gives the same problem for $x_3$. We need at least three rows on each side.

A sixth reading solves this example if it goes to the short side. Counting the whole bank would have missed the problem. When you inspect a proposed purchase, cover the rows supplied by one site. Which directions have just disappeared? Only that site can help with those directions.

[Study 1 in the research companion](https://localsymmetry.github.io/hidden-information-book/study01.html) gives the exact budget for overlapping sensor families and proves it, including the case of known erasures. It also shows why protecting just one answer can be cheaper. For [Problem 2.4](https://localsymmetry.github.io/hidden-information-book/part2-problems.html#problem-2-4), each group of sensors needs one row per private dimension, one more per allowed erasure and $\lfloor p\rfloor$ more for a finite moment of order $p>0$. Apply the rule only when the private dimension is positive.

The meters at the start of the chapter take two linear projections. A neuron applies a nonlinear function to a projection. If we compare two populations by the average response of the neuron, can its choice of function make them indistinguishable in every direction?

#### Sources and contributions for Chapter 6

The pseudoinverse supplies the estimate. Two states producing the same noisy reading prove that no other decoder can improve its worst error. The companion extends the Gaussian example to families whose fields of view overlap.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [6.1](#theorem-6-1) | [Generalized inverse](https://doi.org/10.1017/S0305004100030401) and [worst-case recovery](https://arxiv.org/pdf/2111.02601#page=2) | Match a decoder with a pair of opposite states, even when the state itself is lost |
| One family | [Inverse Wishart calculation](https://arxiv.org/pdf/1903.07571#page=5) and [Gaussian inverse moments](https://arxiv.org/pdf/2602.21487v2#page=9) | Read the threshold for a single preselected direction from the row surplus |
| Overlapping families | [Partition bound](https://tkiraly.web.elte.hu/pub/tkiraly_thesis.pdf#page=35) for intersecting supermodular demands | Identify the cuts to charge and prove necessity at the moment threshold |
| One target | Minimum-norm estimation and independence of projected rows | Find the largest surplus maximizer and repeat after each allowed deletion |

[Full references and proof](https://localsymmetry.github.io/hidden-information-book/study01.html#sources-and-contributions-for-chapter-6) · [Derivations and checks](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/06.md)

---

## Part II Practice Problems & Worked Solutions
### *Interactions, fault correction and the cost of a reliable estimate*

These exercises use the methods and sources in [Chapter 4](https://localsymmetry.github.io/hidden-information-book/ch04.html#sources-and-contributions-for-chapter-4), [Chapter 5](https://localsymmetry.github.io/hidden-information-book/ch05.html#sources-and-contributions-for-chapter-5) and [Chapter 6](https://localsymmetry.github.io/hidden-information-book/ch06.html#sources-and-contributions-for-chapter-6). The numerical examples and worked solutions are Gnomon teaching materials.

<!-- PROBLEM_START: 2.1 | ★ Computation | The cost of a missing column and a missing interaction -->
**(a)** Choose a record uniformly from $\{(0,0),(1,0),(0,1)\}$. Each of two sensors reports one column. Compute the remaining uncertainty when you lose the first sensor, the second sensor or both. Use the largest-fiber count $c_{\mathrm{disc}}$ and then the Shannon average $c_H$. For which measure does supermodularity hold here?

**(b)** Two independent fair switches now take values $-1$ and $+1$. A light comes on only when both switches are up. Let $f$ be 1 when the light is on and 0 otherwise. Find the four Walsh coefficients of $f$. Verify Parseval's identity $\sum_S\widehat f(S)^2=\mathbb E[f^2]$. What fraction of the variance does the best additive fit $a_0+a_1X_1+a_2X_2$ miss?

<!-- SOLUTION_START: Worked solution to Problem 2.1 -->
**(a)** With both columns visible, either measure gives zero. Hide the first column. A final 0 leaves two equally likely records. A final 1 leaves one. The largest fiber has size 2, and it occurs with probability $2/3$.

| Sensors lost | Largest fiber | $c_{\mathrm{disc}}$ in bits | $c_H$ in bits |
|---|---:|---:|---:|
| First | 2 | 1 | $2/3$ |
| Second | 2 | 1 | $2/3$ |
| Both | 3 | $\log_2 3$ | $\log_2 3$ |

The sum of the two individual costs is 2 for the worst case and $4/3$ for the average. Since $4/3<\log_2 3<2$, only the Shannon average satisfies the inequality here.

**(b)** At the only setting with $f=1$, all four Walsh products equal 1. Thus every coefficient $\mathbb E[f\chi_S]$ equals $1/4$, giving
$$f=\frac14(1+X_1+X_2+X_1X_2).$$
The squared coefficients sum to $4/16=1/4=\mathbb E[f^2]$. Omitting the constant leaves variance $3/16$. By orthogonality the best additive fit keeps the first three terms and loses the product. Its mean squared error is $1/16$, or one third of the variance.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 2.2 | ★★ Proof | Locate an error, then find the correction limit -->
**(a)** In the binary Hamming code $[7,4,3]_2$, the check matrix has the labels 1 through 7 as columns, least significant bit first,
$$P_{\mathrm{check}}=\begin{pmatrix}1&0&1&0&1&0&1\\0&1&1&0&0&1&1\\0&0&0&1&1&1&1\end{pmatrix}.$$
Assume at most one bit changed. The received word is $y=(1,1,0,1,0,1,1)^\top$. Compute the syndrome $P_{\mathrm{check}}y$ modulo two, identify the changed bit and recover the original codeword.

**(b)** A different bank has target distance $d_T=4$. Explain why it can correct one error together with one known erasure. Without erasures, can three changes turn a valid word into a valid word for a different target? Can the bank always correct two errors? Explain how your two answers fit together.

**(c)** Over $\mathbb F_2$, take $f(X)=X^4+X^3+X^2+X$. Find $f'$ and $f''$, then the Hasse derivatives $D^{[1]}f$ through $D^{[4]}f$. Which term contributes to the fourth but to none of the first three?

<!-- SOLUTION_START: Worked solution to Problem 2.2 -->
**(a)** Add columns 1, 2, 4, 6 and 7 of $P_{\mathrm{check}}$. The row sums are $2,3,3$, so the syndrome is $(0,1,1)^\top$. This is column $0\cdot1+1\cdot2+1\cdot4=6$. Flip bit 6 to obtain $\widehat c=(1,1,0,1,0,0,1)^\top$. Its syndrome vanishes because the flip adds the original syndrome a second time.

**(b)** One erasure leaves distance at least 3, enough to correct one error by Theorem 5.1 (`CODE.U1`). Three changes without erasures fall short of the distance 4 to any conflicting valid word.

Now choose two words at distance 4 with different targets. On the four differing positions, take two readings from the first word and two from the second. The resulting word is two changes away from each. It must be invalid because any assigned target would conflict with at least one of the originals at distance 2. We can detect this fault but cannot correct it. Changes between valid words for the *same* target can still go undetected.

**(c)** Ordinary differentiation gives $f'=X^2+1$ and $f''=0$. Collect the positive powers of $T$ in $f(X+T)-f(X)$, reducing the coefficients modulo two,
$$f(X+T)-f(X)=(X^2+1)T+(X+1)T^2+T^3+T^4.$$
The four Hasse derivatives are $X^2+1$, $X+1$, $1$ and $1$ in that order. The term $X^4$ contributes only to the last of these. Its three intermediate binomial coefficients are $4,6,4$, all even.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 2.3 | ★★★ Diagnosis | A repair that adds an error and four tests with no common pass -->
**(a)** Use the code in Problem 2.2(a). Starting from the all-zero codeword, flip bits 1 and 2. Apply the decoder that assumes at most one error. How many positions are wrong after the repair? Why does a second check fail to detect the mistake?

**(b)** Four sensors each pass three out of four records. Give explicit agreement sets $S_1,\ldots,S_4$ for which no record passes all four sensors. For ten sensors, how high must each pass rate be to guarantee that at least half the records pass all ten, using only `CODE.U2-A`? Give a bound that works for any number of records.

<!-- SOLUTION_START: Worked solution to Problem 2.3 -->
**(a)** The syndrome is the sum of the first two columns, $(1,0,0)^\top+(0,1,0)^\top=(1,1,0)^\top$, which is column 3. The decoder flips bit 3 and returns `1110000`. Three bits are now wrong. The first three check columns sum to zero, so the returned word is valid.

There is no unused syndrome to flag this case. Zero means no change under the model, and each of the other seven possible syndromes points to a single position. The received word could equally well have come from `1110000` with just bit 3 flipped.

**(b)** Make sensor $i$ fail only record $i$,
$$S_1=\{2,3,4\},\quad S_2=\{1,3,4\},\quad S_3=\{1,2,4\},\quad S_4=\{1,2,3\}.$$
Every record is missing from one set. The joint pass count is $0=4-4(4-3)$, attaining the lower bound.

With ten sensors passing at least a fraction $p$ each, a fraction at least $1-10(1-p)$ passes all ten. Requiring $1-10(1-p)\ge1/2$ gives $p\ge0.95$. At 95% each, ten disjoint sets of failures of size 5 in a file of 100 leave exactly 50 records. With enough records, any smaller guaranteed rate permits disjoint failures covering more than half the file.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 2.4 | ★★★★ Design | A sensor perpendicular to the target and a budget for four families -->
**(a)** Use the two meters from Chapter 6 with $\epsilon=10^{-3}$,
$$A=\begin{pmatrix}1&1\\1&1+\epsilon\end{pmatrix},\qquad y=Ax+\eta,\qquad\|\eta\|_2\le\delta.$$
Find the amplification $\kappa(A,\ell)$ for the unit targets $e_1=(1,0)^\top$ and $\ell_{\mathrm{sum}}=(1,1)^\top/\sqrt2$. Why is the second below 1 when the condition number of $A$ is about 4,002?

Add a row $(0,1)$ measuring only $x_2$. Call the enlarged matrix $A_{\mathrm{new}}$. With the same bound on the length of the entire error vector, by what factor does the worst-case error for $x_1$ decrease? Explain why the extra row helps.

**(b)** Four families of independent Gaussian sensors must survive two arbitrary erasures. Each family has private dimension 3, meaning three independent directions that no other family can measure. Consider the largest amplification over all unit targets and all choices of two lost rows. Apply the rule at the end of Chapter 6 to one family at a time. How many rows are needed, at least, for almost-sure recovery, a finite mean and a finite mean square? What further check would establish that these bounds are attainable?

<!-- SOLUTION_START: Worked solution to Problem 2.4 -->
**(a)** The inverse transpose sends $e_1$ to $(1001,-1000)^\top$. For the second target divide the first reading by $\sqrt2$. By Theorem 6.1 (`U.2-L`), the two amplifications are
$$\kappa(A,e_1)=\sqrt{1001^2+1000^2}\approx1414.92,\qquad \kappa(A,\ell_{\mathrm{sum}})=1/\sqrt2\approx0.7071.$$
The condition number compares the longest and shortest axes of the image of the unit circle. The sum already has its own measurement, so it needs no subtraction of nearly equal readings.

For the new matrix, the minimum-norm weights are $u=A_{\mathrm{new}}(A_{\mathrm{new}}^\top A_{\mathrm{new}})^{-1}e_1$. The squared norm is the first diagonal entry of the inverse of
$$A_{\mathrm{new}}^\top A_{\mathrm{new}}=\begin{pmatrix}2&2+\epsilon\\2+\epsilon&3+2\epsilon+\epsilon^2\end{pmatrix}.$$
Its determinant is $2+\epsilon^2$, so
$$\kappa(A_{\mathrm{new}},e_1)=\sqrt{\frac{3+2\epsilon+\epsilon^2}{2+\epsilon^2}}\approx1.225153.$$
Dividing the old amplification by the new gives the reduction factor
$$\sqrt{\frac{2{,}002{,}001(2+\epsilon^2)}{3+2\epsilon+\epsilon^2}}\approx1{,}154.89.$$
One simple estimator already explains most of the gain. Use $y_1-y_3$ to cancel $x_2$ directly. It has amplification $\sqrt2$ even when the first two rows coincide. The optimal estimate uses all three rows.

**(b)** Each family requires $3+2+\lfloor p\rfloor$ rows. Adding the four separate demands gives

| Requirement | Rows per family, at least | Total, at least |
|---|---:|---:|
| Recovery after erasures ($p=0$) | 5 | 20 |
| Finite first moment ($p=1$) | 6 | 24 |
| Finite second moment ($p=2$) | 7 | 28 |

Check the balanced allocations against every larger group of families with positive private dimension. [Study 1](https://localsymmetry.github.io/hidden-information-book/study01.html#sensors-with-different-fields-of-view) proves that passing every such check is enough (`U.5`). For example, with four mutually orthogonal three-dimensional subspaces spanning $\mathbb R^{12}$, a group of $h$ families has private dimension $3h$. Each balanced allocation supplies $h(3+2+\lfloor p\rfloor)\ge3h+2+\lfloor p\rfloor$, so all three bounds are attained.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->
