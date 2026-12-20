# Proofs and limits for the probe experiments

[Chapter 14, Theorem 14.4](https://localsymmetry.github.io/hidden-information-book/ch14.html#what-does-the-signal-carry) · [Experiments](Probes.md) · [Python checks](check_probes.py)

These are small, fully specified models. Their purpose is to test what an interpretation procedure is entitled to conclude. Statements about exact function values need separate statistical work when estimated from samples.

## 1. A stronger threshold when every answer is attainable

Use the hypotheses of Theorem 14.4. Each site has one of $n$ true values and stores one of $n$ code symbols before the query. There is one fixed target transcript for each ordered value pair, distinct across pairs. One deterministic reader sees exactly the two ordered codes. Sample a path in one world so that each edge, together with its world, has the evaluation law. The three consecutive values $A,B,C$ are jointly uniform. Let $e$ be the edge error for the entire transcript.

**Claim.** If every target occurs somewhere in the reader's image, the sharp sufficient condition for a single common codebook is

$$
e<\frac{2(n-1)}{n^3}.
$$

For $n=6$ this is $5/108$. This requires access to the complete reader table or separate evidence of surjectivity. Without it use the chapter's sharp threshold $1/n^2$.

**Proof.** Let $(u(a,b),v(a,b))$ be the unique input for the target of $(a,b)$. Write $E_1,E_2$ for edge failures and $m$ for the chance that $v(A,B)\ne u(B,C)$. Then $m\le 2e$. If each inverse coordinate varies somewhere with its unwanted argument, each has at least two varying slices, by counting occurrences as in the chapter. At a fixed $B=b$ where just one slice varies, disagreement is at least $1/n$. Where both vary their independent frequency vectors have squared Euclidean norms at most $((n-1)^2+1)/n^2$. Cauchy–Schwarz gives disagreement at least $2(n-1)/n^2$. Thus each varying slice contributes at least $(n-1)/n^2$ conditionally. Averaging over $b$ gives $m\ge 4(n-1)/n^3$.

Otherwise reverse the path and transpose the reader and target arguments if needed, so the first inverse coordinate depends only on the first value. It is a permutation by counting. Rename symbols to obtain $u(a,b)=a$. Then $v(a,b)=\pi_a(b)$ for permutations $\pi_a$. Let $r$ be the total number of displaced entries. Thus $m=r/n^2$. For $r\ge4$, the bound $e\ge m/2$ suffices. For $r=0$ we are done. A permutation cannot move just one entry.

If $r=2$ or $3$, all displacements lie in one row. Write $d_1,d_2$ for displacement at $(A,B),(B,C)$ respectively. A first displacement forces failure on the first or second edge. Since the two edges have the same law,

$$
e=\Pr(E_1\cap d_1)+\Pr(E_2\cap d_2^c)
\ge \Pr(d_1\cap d_2^c)\ge \frac r{n^2}-\frac r{n^3}.
$$

Indeed, two consecutive displacements require $A$ and $B$ both to be the one exceptional row and $C$ to be one of its $r$ displaced columns. This proves the threshold.

**Equality.** On a four-cycle draw labels uniformly subject to $X_0+X_1=X_2+X_3$ modulo $n$. Every triple is uniform. Use uniform directed neighbors and continue around the cycle in the same direction. Let the reader exchange the targets of $(a,b)$ and $(b,a)$ for fixed distinct $a,b$, changing nothing else. Write each label unchanged except on the two alternating $a,b$ worlds, where all four labels are exchanged. With unchanged labels the error was $2/n^2$. Each exceptional world has probability $1/n^3$ and goes from total failure to total success. The reader covers every target. Its diagonal forces any common codebook to be the identity, which fails on the swapped pair.

**Nearly uniform triples.** For the chapter's argument, let the smallest ordered-pair mass be $p_*$ and the TV distance of the true triple law to uniform be $\tau$. If $e<p_*$ the reader covers every target. A nonstandard inverse would cause middle disagreement with probability at least $2/n^2$ under uniform triples, hence at least $2/n^2-\tau$ under the actual law. So $2e+\tau<2/n^2$ suffices along with coverage. This is a population statement. Using a fitted or empirical error needs an upper bound on true error.

## 2. Changing partners

Once the decoder is known, let $S$ be the roles written incorrectly in a particular world. For a pair law $P$, let $h_P(S)$ be the probability that at least one endpoint belongs to $S$. This is the exact transcript error in that world. The sharp distribution-free multiplier for replacing $P$ by $Q$ at a fixed world is therefore

$$
\max_{S:h_P(S)>0}\frac{h_Q(S)}{h_P(S)}
$$

provided a set invisible to $P$ is also invisible to $Q$. A violating invisible set gives no finite multiplier. Every error mask can be realized by changing one code on each marked role. For pair laws with equal expected endpoint counts per role, the multiplier is at most two since an edge hitting $S$ touches it once or twice. Match the role exposure **within each world**. Averages over different worlds do not give this implication.

For uniform neighbor pairs on six roles the sharp factors are $4/3$ for pairs at distance two and $3/2$ for opposite pairs. See the chapter for the former. For the latter use $\min(2k/6,1)$ as an upper bound against at least $(k+1)/6$ neighbor error for $0<k<6$ marks. Three consecutive marks attain equality.

**Why pairwise uniformity can fail.** Take two independent uniforms modulo six and continue $X_{i+2}=X_{i+1}-X_i$ modulo six. The sequence has period dividing six. Any two components of a consecutive triple are independent uniform, but the third is determined. Negate every stored code exactly when all six labels are even. Decode by negating both codes exactly when both are even. Two adjacent labels are even if and only if all are. Familiar error vanishes in both directions. Opposite labels are negatives of each other. The decoder fails there when $X_i$ is 2 or 4 and $X_{i+1}$ is odd, a probability of $1/6$.

**A possible training experiment.** Use six roles carrying permutations of three tracks. The four questions in Chapter 14 make the ordered pair of permutations observable. Assign each role its own random bijection between six tokens and permutations, fixed across splits. Enumerate worlds by the sum of token indices modulo six. Each residue contains 7,776 worlds and has every five-role marginal uniform. Use residue 0 to train, 1 to validate, 2–5 to test. Train both directions of the ring or repeat the opposite matching twice, giving 373,248 one-answer examples per arm. Test distance-two pairs on old and new worlds. Report all-four accuracy, individual queries and the difficult subgroup from the chapter, with no teacher forcing across questions. Test the restricted two-symbol reader separately from an unrestricted transformer. The guarantee concerns the actual distribution a reader attains. A model might memorize all 36 entries and still implement a shared code. The theorem does not require an internal algorithm for composing permutations.

## 3. Two routes with the same responses

Generalize the chapter's three signs. For any $k\ge2$, draw $U=a$ uniformly from the two signs. Draw two independent vectors conditional on $a$, each uniform among sign vectors of length $k$ with product $a$. Denote the two products by $T,V$. Keep the chapter's two circuits $D_A=U-V$, $Y_A=q(T+D_A)$ and $D_B=T-V$, $Y_B=q(U+D_B)$. Both branches vanish on all ordinary inputs. Both output maps agree on every state at the cut consisting of $U$ and the two vectors, even if interventions are adaptive. The graph identity is hidden and internal nodes cannot be observed in this arm.

A donor flips the underlying sign, keeping the first $k-1$ masks in each vector. Copying only $U$ or only the last coordinate of the first vector changes one entry by two and yields $-qa$ on either circuit for every question. Every marginal on at most $k$ coordinates is still uniform under either edit. Indeed any strict subset of a vector is conditionally uniform independent of $a$. If a whole vector is taken, it fills the entire budget and is marginally uniform. The two vectors are conditionally independent. This statement compares coordinate marginals, not arbitrary statistics. The product $UV$ uses $k+1$ coordinates and distinguishes the edits. It still cannot reveal which graph produced the output.

Clamp the named branch $D$ to zero after the $U$ edit. The two predictions become $qa$ and $-qa$. In a different, easier decoy with output $qT+(U-V)$, the $U$ edit works for $q=+1$ and fails for $q=-1$. This gives three distinct cases for a benchmark. One question suffices, a second question is needed, or access inside the circuit is needed.

## 4. Physical writes and crossed copies

**One dimension can cost many writes.** Store $C=x$ and $L_i=v_i+\beta_i x$. Read $C+\sigma(L_i-\beta_i C)$ for either sign. Changing only $C$ by $\Delta x$ produces error $-\sigma\beta_i\Delta x$ relative to an ordinary change of $x$. Both signs determine $C$ by averaging and $L_i-\beta_i C$ by differencing. Thus a nonzero change of $x$ with all $v_i$ preserved requires exactly $1+|\operatorname{supp}\beta|$ scalar writes at this physical cut. The entire edit vector spans one dimension.

**Tied copies cannot see alternating bilinear terms.** Compare $F(a,b)=a_1b_1-a_2b_2$ with $G(a,b)=(a_1-a_2)(b_1+b_2)$. On the diagonal they agree as functions, hence all derivatives of the restricted functions agree. On the two ordered crossings of the standard basis, $F$ gives zero twice and $G$ gives $1,-1$. A crossed intervention can test an implemented extension, but the diagonal alone cannot prefer one.

## 5. A local geometric diagnostic

Measure the writer differential $J_b$ of cell $b$ against shared source coordinates at a single base point. Let $D_{qb}$ be the differential from that cell to answer $q$, perturbing all uses of the cell together and fixing the other cells. Assume differentiability, a fixed read pattern and no bypass. Use calibrated Euclidean source and answer units and the spectral norm. Then

$$
H_{qb}=D_{qb}J_b,\qquad H_q=\sum_{b\in B_q} H_{qb}.
$$

A differentiable change of coordinates inside a cell with differentiable inverse at the tested point cancels out by the chain rule. Arbitrarily mixing different cells changes the experiment. A simple crossed-context example is the all-ones two-by-two matrix versus the identity. They agree on the diagonal and have ranks one and two. Such rank measures local linear capacity only when the rows and columns factor through the same state at the same base point.

Let the target $T_p$ have rank $r$ equal to the sum of cell widths read by $p$. Suppose $\|H_p-T_p\|\le\epsilon_p<\sigma_r(T_p)$. Then $H_p$ has rank exactly $r$ and its row space equals that of the stacked writers it reads. For every shared cell $b$ also used by $q$ and every $v\in\ker T_p$,

$$
\|H_{qb}v\|\le\|H_{qb}\|\,\frac{\epsilon_p}{\sigma_r(T_p)}\|v\|.
$$

Indeed for a unit vector $w$ in the kernel of $H_p$, its projection onto the target row space has norm at most $\epsilon_p/\sigma_r(T_p)$ by applying $T_p$. The reverse projection bound, from the kernel of $T_p$ onto the row space of $H_p$, is identical. To see this, take orthonormal column bases $U,V$ of the two row spaces. The squared norms of the two cross projections are both $1-\sigma_{\min}(U^\top V)^2$, since transposition preserves singular values. Now the rows of $H_{qb}$ lie in the row space of $H_p$.

**An obstruction with a price.** Three scalar cells serve readers A, B, C on pairs 12, 23, 13 respectively. The targets are $(x,z),(y,z),((x+y)/\sqrt2,z)$. Their individual and pairwise stacked ranks are 2 and 3, the same as those of the three coordinate pairs. Assume uniform differential error at most $0<\epsilon<1$. Put $g=\max_b\|H_{Ab}\|$. The second cell is shared with B, whose target kills $e_x$, so its contribution on $e_x$ is at most $g\epsilon$. For the first cell, split $e_x=e_y+(e_x-e_y)$. A kills the first direction in its target and C kills the second. Thus the first cell contributes at most $(1+\sqrt2)g\epsilon$. The A response has norm at least $1-\epsilon$. Consequently

$$
g\ge\frac{1-\epsilon}{(2+\sqrt2)\epsilon}.
$$

Zero error is impossible by the same argument. Store $(z+\delta x,z,z-\delta y)$. A and B subtract and divide by $\delta$ to recover their first answers and use the middle cell for $z$. C takes the difference divided by $\delta\sqrt2$ and the mean. Its error is $\delta/\sqrt2$ in operator norm. The required gain thus grows on the order of $1/\epsilon$. With spare width, put $(x,z)$ and $(y,z)$ in the outer two cells and zero in the middle. All readers can now be exact. The rank equality was essential.

These are algebraic statements about declared access and differentials. They do not identify a unique implementation in an unrestricted model. Run [the checks](check_probes.py) to reproduce the finite examples. The [field guide](Probes.md) credits related interpretability work.
