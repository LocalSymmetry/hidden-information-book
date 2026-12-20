# What should a network keep?

*Hidden Information · Mathematical companion to Chapter 15 · 20 December 2026*

[Read the chapter](https://localsymmetry.github.io/hidden-information-book/ch15.html#what-should-a-network-keep) · [Change the wiring](https://localsymmetry.github.io/hidden-information-book/labs/selectivity.html) · [Reproduce the calculations](check_selectivity.py)

Two networks agree on every clean input. Which would you build? What could you learn by inspecting the one you already have?

Start with a task table. At each cut, ask what the rest of the computation could ever need to know. In a bilinear tree that question determines a vector space, the essential part of each merge and the minimum width. Once noise is specified it also determines how much signal to put in each direction. We can invert the construction to locate excess error in an existing tree.

There are two applications. In §4 we optimize **all** binary trees for a family of matching tasks. In §5 we change the model to the actual dot product of a query with a key difference. We obtain a criterion for which heads can share keys without paying extra squared error in attention log odds.

## 1. The information forced across a cut

Let $T(x_1,\ldots,x_n)\in\mathbb R^o$ be a nonzero finite table, $n\ge 2$. The inputs have a full-support product law $p$. The tree is full, rooted and binary. Each input is used at one leaf, each nonroot node sends one vector to its parent and the root outputs the answer. Leaf functions are arbitrary. Each merge, including the root, is bilinear. There are no extra paths, biases at merges or tied parameters. We require exact clean evaluation at every input.

Write $t(x)=\sqrt{p(x)}T(x)$. A subtree is indexed by its leaf set $S$. Let $M_S$ be $t$ unfolded with $x_S$ on rows and all remaining inputs and the output index on columns. Choose orthonormal columns $U_S$ spanning its range, of dimension $r_S$. Put

$$
f_S(x_S)=U_S[x_S,:]^\top/\sqrt{p_S(x_S)}.
$$

These vectors have identity second moment. A **task distinction** between two local settings exists exactly when their $f_S$ vectors differ. Indeed the two corresponding rows of $T$ agree on every completion exactly when the two rescaled rows of $M_S$ agree. The columns of $M_S$ and $U_S$ have the same span. The same argument works for any linear contrast of settings, with the same probability rescaling.

If a clean message $h_S$ has weighted row matrix $X_S[x_S,:]=\sqrt{p_S(x_S)}h_S(x_S)^\top$, then $M_S=X_S D_S$. Hold the other inputs fixed and the remaining map is linear in this message. Thus $\operatorname{im}U_S\subseteq\operatorname{im}X_S$. The task forces at least $r_S$ coordinates. Its forced space is a space of **functions on settings**. No particular neuron has been identified.

For children $L,R$ of $S$, every fiber in the parent space is fixed by the child projections acting on the respective tensor factors. The projections commute and their product projects onto the tensor product of the two ranges. Thus

$$
U_S=(U_L\otimes U_R)B_S^\top,\qquad
B_S=U_S^\top(U_L\otimes U_R),\qquad B_SB_S^\top=I.
$$

In coherent index order $f_S=B_S(f_L\otimes f_R)$. At the root put $B_0=t_{\rm out}(U_L\otimes U_R)$, with output on rows. This is the classical nested-basis construction. All widths are attained together. Since the clean child vectors span and every combination occurs, at minimum width the merge is forced up to invertible changes of message coordinates.

**Which interactions are necessary?** Given two specified subspaces of child contrasts in this representation, with orthonormal bases $F,G$, test $B_S(F\otimes G)$. Its rank counts the independent parent directions produced. If it vanishes the interaction is dispensable. If it is nonzero, deleting it at minimum width changes some clean answer. For a nonroot merge, every nonzero parent direction is detected on some completion by the full rank of its task unfolding. The test transports under changes of basis. A list of nonzero entries generally does not.

## 2. An exact noise optimum and its inverse audit

At each nonroot message impose a clean power bound $\mathbb E\|h_S\|^2\le P_S$ with $P_S>0$. After computing that message from its possibly noisy children, add a centered random vector with covariance $z_S I$, $z_S>0$. All such vectors are independent of each other and the inputs. There is no root noise. The units are fixed physical coordinates, with variance **per coordinate** and power **per message**. We place no other constraint on the weights.

Set

$$
Z_S=U_S^\top X_S,\quad K_S=Z_SZ_S^\top,\quad
\operatorname{tr}K_S\le\|X_S\|_F^2\le P_S .
$$

The rank of $M_S$ implies $Z_S$ has full row rank. Thus $K_S$ is positive definite. It records the power projected onto the necessary functions, in their orthonormal coordinates.

An antichain $A$ is a nonempty set of nonroot nodes with no ancestor pair. Unfold the union of their leaves as rows of $M_A$, grouped in a fixed order. Write $D_A$ for the coefficient array obtained by replacing their messages by free vectors and evaluating everything else cleanly. The physical message indices are rows, the outside settings and output index are columns. Weight those columns by the square root of the outside probability. Define

$$
z_A=\prod_{S\in A}z_S,\qquad
C_A=\left(\bigotimes_{S\in A}U_S^\top\right)M_A,\qquad
D_A^*=\left(\bigotimes_{S\in A}Z_S^\top K_S^{-1}\right)C_A .
$$

### Theorem A. Exact decomposition

Among all widths and all exact implementations, the smallest expected squared output error is the minimum over $K_S\succ0$, $\operatorname{tr}K_S\le P_S$ of

$$
\Phi(K)=\sum_A z_A\operatorname{tr}
\left[C_A^\top\left(\bigotimes_{S\in A}K_S^{-1}\right) C_A\right].
$$

This objective is strictly convex and has a unique solution $K^*$ in the chosen bases. For any exact network, including a wider one, put $\bar K_S=P_SK_S/\operatorname{tr}K_S$. Its error $\mathcal L=\mathbb E\|\widetilde T-T\|^2$ satisfies

$$
\begin{aligned}
\mathcal L-\Phi(K^*)={}&
[\Phi(K)-\Phi(\bar K)]\\
&+[\Phi(\bar K)-\Phi(K^*)]\\
&+\sum_A z_A\|D_A-D_A^*\|_F^2 .
\end{aligned}
$$

Each line is nonnegative. In this order the lines charge for unused or off-task power, allocation within the required space, and responses to extra directions. The order of the two counterfactual changes matters for assigning their numerical costs.

**Proof.** Expand the output in all added errors. A disturbance at a node replaces its whole subtree in that term, so its descendants cannot occur in the same monomial. Distinct branches multiply. This gives exactly the antichains, allowing zero coefficients. Different antichains are orthogonal in expectation by conditioning on an error in just one of them. Independence and the covariance assumption give $\mathcal L=\sum_A z_A\|D_A\|_F^2$. This is exact at finite variance and needs no Gaussian assumption.

The clean evaluation gives $M_A=(\bigotimes X_S)D_A$. Projecting gives $C_A=(\bigotimes Z_S)D_A$. The unique minimum Frobenius norm solution of this last equation is $D_A^*$ because each $Z_S$ has full row rank. The remainder lies in the kernel, orthogonal to that solution. Summing Pythagoras gives the last line and $\Phi(K)$. Rescaling to $\bar K$ can only decrease every term. Singletons make the decrease strict if any trace is slack.

The separate minima are simultaneously attainable. Use width $r_S$ and send $K_S^{1/2}f_S$. Undo the child changes of coordinates before each canonical merge, then apply the parent change, omitting it at the root. Now every $Z_S$ is square invertible. All projected equations have unique solutions and every remainder vanishes. Wider implementations can embed these messages isometrically and ignore the remaining coordinates.

For joint convexity, vary the matrices along a line of symmetric directions $H_S$. Congruence reduces the inverse factors to $(I+tF_S)^{-1}$ at zero with $F_S=K_S^{-1/2}H_SK_S^{-1/2}$. Lift each $F_S$ by identities on the other factors and denote the lift by $\widehat F_S$. Differentiating the product twice at zero gives

$$
\left(\sum_{S\in A}\widehat F_S\right)^2+\sum_{S\in A}\widehat F_S^2\succeq0 .
$$

The lifts commute. Undo the congruence and take the indicated quadratic forms. The singleton $C_SC_S^\top$ is positive definite, so every nonzero direction is strictly penalized somewhere, and approaching singularity costs unbounded error. Trace caps bound the domain. This proves existence, uniqueness and saturation of all trace caps. The matrices are unique relative to the chosen task bases. Physical orientations need not be unique. $\square$

### Theorem B. A local test for the entire last line

Put $W_S=\operatorname{im} Z_S^\top$ in the physical message space. At the root take $W_0$ to be the **entire output space**, including any component that vanishes on clean inputs. Write $J_S$ for the physical merge as a linear map on a tensor product. The following conditions are equivalent.

1. Every response remainder in Theorem A vanishes.
2. It vanishes at every pair of siblings.
3. At every merge $J_S^\top W_S\subseteq W_L\otimes W_R$.

Thus at the global optimum we have $K=K^*$, $X_S=U_SZ_S$, and each merge projected onto the parent's active space ignores every term containing an inactive child direction. These conditions also suffice. This permits unused internal computations that can never reach the answer.

**Proof.** The first implies the second. For siblings, the minimum response has columns in $W_L\otimes W_R$. Inserting a clean sibling yields singleton response columns in the remaining $W$. Their span is the entire $W$ by the cut rank. For parent $S$, the pair response is $J_S^\top D_S$, with the outside indices in the same order. At the root use $D_0=I$. This proves the third condition. Conversely start with the root and pull back through each merge until reaching the antichain. Contract the other branches with clean messages. The resulting columns lie in $\bigotimes W_S$, where the projected equations have unique solutions. This gives the first condition. Finally $\operatorname{tr}K_S=P_S$ forces $X_S=U_SZ_S$ by orthogonal projection. $\square$

**Why single-site tests miss a cost.** Let two clean messages be $(u,0)$ and $(v,0)$. Use $uv+2ab$ on generic messages $(u,a),(v,b)$. Each disturbance alone in the extra coordinate has no effect. Together they add $4z_Lz_R$ to the error. The code embeds this merge in a three-leaf example. The two relevant variances are $0.25$ and $0.16$. The extra cost is $0.16$. The total error $0.80366216$ separates into the optimum $0.45677169$ and excesses $0.07192947$, $0.11496100$, $0.16000000$ in the displayed order.

## 3. Computing the optimum without enumerating error subsets

There can be exponentially many antichains. Two passes through a fixed tree suffice to evaluate the objective and gradient once the task cores are available.

**Up.** Work in the coordinates of $f_S$ just after undoing the change of basis. The uncentered second moments of noisy signals obey

$$
\begin{aligned}
V_{\rm leaf}&=I+z_S K_S^{-1},\\
V_S&=B_S(V_L\otimes V_R)B_S^\top+z_S K_S^{-1},\\
V_0&=B_0(V_L\otimes V_R)B_0^\top,\\
\Phi(K)&=\operatorname{tr}V_0-\|t\|_F^2 .
\end{aligned}
$$

Independence gives the product of moments. Conditional on the inputs the noisy output has mean $T$, by the expansion in §2. To audit an existing network use its physical cores, leaf moments $X_S^\top X_S+z_S I$ and internal increments $z_S I$. That gives $\mathcal L$. Subtracting the canonical calculation at its $K$ measures the entire last line of Theorem A.

**Down.** Use the trace inner product. Set $E_0=I$ and define the left environment by

$$
\langle E_L,H\rangle=\langle E_S,B_S(H\otimes V_R)B_S^\top\rangle
$$

and symmetrically for the right. It measures the price at the answer of changing one moment. With other matrices fixed, all dependence on $K_S$ is through $z_S\operatorname{tr}(E_S K_S^{-1})$. The singleton term makes $E_S$ positive definite. Cauchy–Schwarz applied to $K_S^{1/2}$ and $K_S^{-1/2}E_S^{1/2}$ gives the exact conditional update

$$
K_S\ \leftarrow\ P_S\frac{E_S^{1/2}}{\operatorname{tr} E_S^{1/2}} .
$$

Refresh affected moments and environments before each successive update. A **simultaneous** step with stale values has no convergence guarantee here. Cyclic exact updates converge. Indeed, a sublevel set is compact inside the positive cone. A full sweep is continuous and strictly decreases the objective unless every update is already fixed. The decreasing objective has a limit, so every accumulation point at sweep boundaries is fixed. A coordinate minimum satisfies the first-order inequality on the product domain. By strict convexity it is the unique optimum. Continuity then gives convergence within each sweep as well.

For any feasible point the gap has a computable upper bound,

$$
0\le\Phi(K)-\Phi(K^*)\le
\sum_S z_S\left[P_S\lambda_{\max}(K_S^{-1}E_SK_S^{-1})
-\operatorname{tr}(E_SK_S^{-1})\right].
$$

Use the supporting hyperplane of the convex objective and maximize the corresponding linear form over each trace ball. The bound is mathematical. A numerical evaluation without interval rounding is a floating-point check.

**A noisy sibling can rotate the optimal directions.** Use two leaves and two weighted output slices

$$
T_1=\begin{pmatrix}3&0\\0&1\end{pmatrix},\qquad
T_2=\begin{pmatrix}1&1\\0&0\end{pmatrix}
$$

with both powers and variances one, in the original row and column bases. The clean left Gram is $\operatorname{diag}(11,1)$. If $K_L^*$ were diagonal, $E_R=\sum_i T_i^\top(I+(K_L^*)^{-1})T_i$ would have positive off-diagonal. Its square root does too by the two-dimensional square-root formula, so $(K_R^*)^{-1}$ has negative off-diagonal. But then the off-diagonal of $E_L$ is $3[(K_R^*)^{-1}]_{12}\ne0$, contradicting the left update. The computed left entry is about $-0.011059$. Using both clean singular bases with power proportional to singular values gives loss $76.24775$, compared with $74.96785$ after optimization.

**Small noise.** If $z_S=\tau c_S$ for positive constants $c_S$, then as $\tau\downarrow 0$ the optimum is

$$
\tau\sum_S\frac{c_S}{P_S}\|M_S\|_*^2+O(\tau^2).
$$

Minimize the singleton terms as above, dropping nonnegative higher terms for a lower bound. For an upper bound insert those same fixed matrices in the whole finite sum. Here $\|\cdot\|_*$ is the sum of singular values. The leading score is additive across cuts. Once spectra are known, minimizing over binary trees takes a subset recursion with $O(3^n)$ candidate splits, adding the parent score to the best two child costs, and zero parent score at the root. At finite noise this simple additive optimization can select the wrong tree.

## 4. Optimizing the whole architecture

### Flat spectra

Suppose $\|t\|_F=1$, $P_S=1$, $z_S=z>0$ and every required cut has equal nonzero singular values. Then $K_S^*=I/r_S$.

To see this, insert these matrices. Every nonroot $V_S$ is scalar times identity since $B_SB_S^\top=I$. In the downward recursion every sibling thus scales its clean contribution by a scalar. Consequently $E_S$ is proportional to the clean environment $U_S^\top M_SM_S^\top U_S=I/r_S$. The conditional optima are exactly the matrices we inserted, proving joint optimality. For this class the precise answer needs only scalar arithmetic,

$$
v_{\rm leaf}=1+r_S z,\quad
v_S=v_L v_R+r_S z,\quad
\mathcal L^*=v_L v_R-1\quad\text{at the root}.
$$

If all cuts of the task have flat spectra, minimize the product over all splits at each subset. Both child moments are positive, so independent minimization is exact. For a width cap discard any nonroot subset exceeding it. The search takes $O(3^n)$ split evaluations and $O(2^n)$ storage once ranks are known.

One source of such tasks is a simple graph $G$ on fair bits. Put $T(x)=(-1)^{\sum_{ij\in E(G)}x_i x_j}$. The rank for a cut is $2^\rho$ with $\rho$ the binary rank of the cut adjacency matrix. Remove within-side signs by row and column sign changes. The remaining rows are Walsh characters indexed by the binary image of local settings. Distinct characters are orthogonal and each has the same multiplicity. This proves both claims about the spectrum. The connection to graph states and rank-width is classical. Here the cost of a tree depends on how the cuts nest as well as their ranks.

### Theorem C. All trees for independent matching tasks

Use $2m$ independent uniform symbols from an alphabet of size $d\ge2$, with prescribed pairs. The scalar target is

$$
T=d^{m/2}\prod_{j=1}^m {\bf1}\{x_{2j-1}=x_{2j}\}.
$$

Its mean square is one. A cut separating $b$ pairs has flat spectrum of rank $d^b$, by taking tensor products of the individual pair tables. An intact pair costs a factor of one in the rank. Each split pair costs exactly $d$.

Let $q=1+dz$ and $A=q^2+z$. For $k$ pairs, count a fictitious noise increment $z$ at the top of the even subtree. The best such moment is

$$
E_1=A,\qquad
E_k=q^2 E_{k-1}+z\,[1+\min(E_{k-1},d q)]\quad(k\ge2).
$$

The optimal root **squared error** is $E_m-z-1$. This takes $O(m)$ arithmetic operations with constant working storage. The exact optimum can be achieved with maximum message width $d$.

- While $E_{k-1}<dq$, attach a completed pair to the current subtree.
- Once $E_{k-1}>dq$, attach the next pair one symbol at a time.
- At equality both choices tie. The moments strictly increase with $k$, so the optimal construction changes form at most once along its length.

**Proof.** First hold the unlabelled tree shape fixed. An even-size subtree splits at least zero pairs, an odd one at least one. These lower bounds are attainable simultaneously. Pass one unpaired leaf upward from each odd subtree. Whenever two meet, pair them. Assign the task's labels to the resulting pairs. Strict increase in every nonroot rank makes this optimal, and forces these parities in every optimum.

Let $f_n$ denote the minimum moment including top noise. This gives the unrestricted recursion $f_1=q$ and, for $n\ge2$,

$$
f_n=z\,d^{n\bmod 2}+\min_{1\le i\le n/2} f_i f_{n-i}.
$$

Write $E_k=f_{2k}$ and $O_k=f_{2k+1}$, with $O_0=q$. Induct on the total number of leaves.

For an odd total, consider a split $E_i O_j$ with $j\ge1$. By induction $O_j=q E_j+dz$, and $E_{i+j}\le E_iE_j+z$. Thus $E_iO_j-qE_{i+j}\ge z(dE_i-q)>0$, since $E_i\ge q^2$. A singleton child wins. This proves $O_k=qE_k+dz$ for $k\ge1$.

For an even total with two odd children, if $i,j\ge1$ then

$$
O_i O_j-qO_{i+j}
\ge qz[d(E_i+E_j)-q-d]+d^2z^2>0.
$$

Here again use $E_{i+j}\le E_iE_j+z$. The best odd split therefore has a singleton on one side.

For two even children of sizes $2i,2j$ with $i,j>1$, choose the order $E_i\le E_j$. If $E_i=E_aE_b+z$ from an even split, regrouping the product as $E_a(E_b E_j+z)$ saves $z(E_j-E_a)>0$ before the common top increment. If $E_i$ came from an odd split, then $E_i=q^2 E_{i-1}+(dq+1)z$. Since $E_{i+j-1}\le E_{i-1}E_j+z$, the product $E_iE_j$ exceeds the singleton alternative $q O_{i+j-1}$ by at least

$$
z[(dq+1)(E_j-1)+1-q^2]>0 .
$$

Thus an optimal even split has a completed pair on one side. The only two candidates are $AE_{k-1}+z$ and $q^2 E_{k-1}+(dq+1)z$. Taking their minimum proves the claim and accounts for all ties. $\square$

For four bits with $d=2$, the difference **chain minus balanced** is $z(1-z-4z^2)$. The balanced tree wins below $(\sqrt{17}-1)/8$ and a chain wins above it. Both have six noisy messages and peak width two. The balanced tree uses fewer total coordinates. The chain places more errors above one another, so fewer of them multiply. The comparison fixes power per message and noise per coordinate. Latency and parameter counts are not matched.

### How early can the first change occur?

Write $H_1=A$ and $H_j=AH_{j-1}+z$ for the best construction keeping all pairs intact. For $m\ge2$ its first tie with another shape is at $H_{m-1}=dq$. Indeed $H_j$ strictly increases in $j$, and

$$
H_j/q=A^{j-1}(q+z/q)+(z/q)\sum_{i=0}^{j-2}A^i
$$

strictly increases from one to infinity with $z$. Call the unique crossing $z_m$. Set $\lambda=2d+1$. At $z=c/m$, the left side for $j=m-1$ tends to $e^{\lambda c}+(e^{\lambda c}-1)/\lambda$. Bracket the unique crossing by fixed $c$ on either side of its limit. This proves

$$
m z_m\longrightarrow \frac{1}{\lambda}\log\frac{d\lambda+1}{\lambda+1}.
$$

For bits the constant is $\log(11/6)/5\approx0.121227$. The variance at each message can be arbitrarily small. The total output error at the transition need not be small.

### A connected task that rewards a wider tree

In the matching example the best peak width stays fixed. Even this can change. Take the graph sign task above on a center with three paths of $L$ vertices each attached to it, $n=3L+1$. Every proper cut has rank at least two by connectivity. One can attain rank two everywhere by starting each arm at the tip, successively adding its vertices inward, then joining whole arms and the center. The first-order score therefore makes every optimal tree have maximum required cut rank two for sufficiently small positive $z$ at each fixed $L$. Throughout this comparison the width of a tree is its minimum sufficient physical width. An implementation can always add unused coordinates. There are finitely many trees.

**Claim.** At $z=1/L$ for $L\ge 6$, a peak-width-four tree beats every width-two tree.

**Proof.** A rank-two task cut has binary adjacency rank one. Its crossing edges form a complete bipartite graph with isolated vertices omitted. In a graph tree these edges all meet a single vertex. This makes the partition compatible with every split obtained by deleting a graph edge. Indeed the component away from the common vertex is monochromatic in that partition. Compatibility means at least one of the four intersections of the two bipartitions is empty.

Suppress the degree-two root of the binary computation tree. Each graph edge split must be displayed by the resulting unrooted binary tree. To prove this, color its leaves by the two sides of that split. The two minimal connected subtrees spanning the colors cannot share an edge, since that edge would then display an incompatible split. They cannot meet just at an internal vertex either, since each would need two incident edges there and only three are available. A separating edge therefore displays the split.

In particular all distal segments of each arm occur as splits. After rooting, at least two arms are oriented with their distal segments of lengths $2,\ldots,L$ as subtrees. Put $B=1+2z$ and divide the optimal output second moment by $B^n$. Keep just these two arms' internal noise increments in addition to all leaf contributions. The recurrence and positivity give the lower bound

$$
\left(1+2z\sum_{k=2}^L B^{-k}\right)^2=(1+B^{-1}-B^{-L})^2 .
$$

Now use one chain that takes arm one from its tip inward, then arm two from its tip inward, then the center and finally arm three outward. Exactly the prefixes of sizes $L+1,\ldots,2L-1$ have binary adjacency rank two, with two disjoint crossing edges. All other proper prefixes have binary rank one. Adding the increments gives the normalized moment

$$
1+B^{-1}-B^{-(n-1)}+B^{-L}-B^{-(2L-1)} .
$$

At $z=1/L$ we have $B^{-1}\ge3/4$ and $B^{-L}<1/4$ (the first three binomial terms already exceed four for $L\ge6$). The width-two lower bound exceeds $9/4$ and the chain is below $9/4$. Thus an optimum needs peak width at least four, even as the per-message variance tends to zero along this family. $\square$

This separates two design choices. On one fixed tree redundant physical coordinates cannot improve Theorem A. A different tree can give useful work to a wider cut.

## 5. Which attention heads can share keys?

The preceding tree result allows a free bilinear output and imposes clean power caps. Actual scaled dot-product attention fixes the pairing. Here we keep that pairing, fix the width $d$ and remove the power caps. This gives a different optimization problem with an exact solution.

For two visible keys $i,j$ in a head, the log ratio of their attention probabilities is their logit difference. With fixed biases removed,

$$
\ell_h(x,y)=q_h(x)^\top[k_h(i)-k_h(j)]/\sqrt d,\qquad y=(i,j).
$$

Use the actual vectors entering the dot product, after positional operations. Fix a finite counterfactual grid of query settings $x$ and key contrasts $y$ with full-support product weights $p_h(x)p(y)$. Every head must use the same ordered columns and column weights. One convenient grid contrasts each key with one common reference. If using all pairs, require consistent differences of key scores. The grid asks how each query would score each contrast, even if a particular crossing was never seen in a prompt.

Set $M_h[x,y]=\sqrt{p_h(x)p(y)}\,\sqrt d\,\ell_h(x,y)$. With positive head weights $a_h$ normalized **within a group**, stack $\sqrt{a_h}M_h$ vertically to form $M$. For one common key representation, the weighted query rows form $Q$ and the weighted key-difference rows form $K$, where

$$
Q[(h,x),:]=\sqrt{a_hp_h(x)}\,q_h(x)^\top,\qquad
K[y,:]=\sqrt{p(y)}\,[k(i)-k(j)]^\top .
$$

Here $K$ is a key table, unrelated to the power matrices of §2. Sharing exactly is feasible if and only if $\operatorname{rank} M\le d$. Necessity follows from $M=QK^\top$. Sufficiency follows by SVD. With all pairs the constructed key columns lie in $\operatorname{im}M^\top$, so after undoing the weights they remain consistent differences. We allow arbitrary tables at these ports. Additional constraints on projection weights or positions can prevent their realization by a given architecture.

Inject independent centered noise after the positions and before the dot product. Covariances on the query and **key difference** are $z_q I$ and $z_k I$, respectively, with both positive. For independent noise of variance $v$ per coordinate at each of two distinct keys use $z_k=2v$. Errors may be shared across heads or contrasts since the criterion is an average of squared marginal errors.

### Theorem D. The exact price of shared keys

The averaged squared log-odds error, including possible clean mismatch, is

$$
\mathcal R(Q,K)=
\frac{\|M-QK^\top\|_F^2+z_k\|Q\|_F^2+z_q\|K\|_F^2}{d}
+z_qz_k .
$$

For exact fit, if feasible, the minimum is

$$
\mathcal R_{\rm exact}^*=z_qz_k+
\frac{2\sqrt{z_qz_k}}{d}
\operatorname{tr}\sqrt{\sum_h a_h M_h^\top M_h}.
$$

**Sharing adds zero cost relative to separately optimized, same-width heads precisely when all the right Grams $M_h^\top M_h$ agree.** Mere equality of ranks, singular values or key subspaces does not suffice.

**Proof.** Expand the perturbed dot product. Query noise times signal, key noise times signal and noise times noise are uncorrelated and centered. Their variances before dividing by $d$ are $z_q\|k(i)-k(j)\|^2$, $z_k\|q_h\|^2$ and $dz_qz_k$. Summing gives the objective.

For a fixed fitted matrix $N=QK^\top$ of rank at most $d$, take its compact SVD $U\Sigma V^\top$ and set $F=\sqrt{z_k}Q$, $G=\sqrt{z_q}K$. The exact excess above the factor optimum is

$$
\begin{aligned}
\|F\|_F^2+\|G\|_F^2-2\sqrt{z_qz_k}\|N\|_*
={}&\|U^\top F-V^\top G\|_F^2\\
&+\|(I-UU^\top)F\|_F^2+\|(I-VV^\top)G\|_F^2 .
\end{aligned}
$$

The cross term is fixed by $FG^\top$. Equality is attained by the balanced factors
$Q=(z_q/z_k)^{1/4}U\Sigma^{1/2}$ and $K=(z_k/z_q)^{1/4}V\Sigma^{1/2}$, padded with zero columns if necessary. For **every** equality case,

$$
KK^\top=\sqrt{z_k/z_q}\,(N^\top N)^{1/2}.
$$

This follows by setting the three squares to zero, which also covers deficient rank. At zero sharing penalty, a common exact optimum must attain each separately achievable minimum because each head weight is strictly positive. Its common $KK^\top$ forces equal right Grams. Conversely equal Grams give the same optimum key Gram, and the stacked nuclear norm equals the separately weighted average. $\square$

In particular, there is an exact diagnostic for a shared group already computing the right scores. Subtract the separate optimum from its measured theoretical risk. The difference splits into the **grouping cost** above and the displayed three squares divided by $d$. One part calls for reconsidering which heads share keys. The other can be addressed by changing coordinates or refactoring within this group.

**Example.** Let $d=2$, $z_q=z_k=1$ and give the two heads equal weight. Take $M_1=\operatorname{diag}(3,1)$, $M_2=-M_1$ and $M_3=\operatorname{diag}(1,3)$. Each alone costs $5$. Pairing 1 with 2 costs $5$ despite reversed preferences. Pairing 1 with 3 costs $1+2\sqrt 5\approx5.47214$. All have identical singular values and use the full key space.

### When exact sharing is impossible

Let $s_i$ be descending singular values of the stack. If mismatch is allowed, write $\gamma=\sqrt{z_qz_k}$. The exact optimum is

$$
\mathcal R^*_{\rm fit}=z_qz_k+
\frac{\|M\|_F^2-\sum_{i\le d}(s_i-\gamma)_+^2}{d}.
$$

This is classical rank-constrained singular-value soft thresholding. Minimize the factor penalty for each fitted matrix as above. The trace inequality aligns the fitted singular vectors with those of $M$. The scalar minimum of $(s-b)^2+2\gamma b$ over $b\ge0$ occurs at $(s-\gamma)_+$. Select at most the $d$ largest savings. These balanced factors generally change clean attention. Exact and approximate modes are separate in the code.

**How to use the calculation.**

1. Declare the task grid, weights, masks, positions, width and error units first. Use separately held-out prompts to test the adequacy of the grid.
2. Form the score contrasts. For observed factors $M_h=Q_h K_h^\top$ in probability-weighted coordinates, the right Gram is $K_h(Q_h^\top Q_h)K_h^\top$. It can be computed without forming the query-by-contrast table. For long grids the nonzero spectrum of a summed Gram can also be obtained by concatenating thin factors and using the smaller Gram.
3. For each candidate group evaluate the cost with weights renormalized inside it. Multiply by its original total weight. At fixed group size two and equal weights, the best pairing is minimum-weight perfect matching with infeasible edges excluded. For larger equal groups the accompanying code uses exact subset search for small head counts.
4. Reconstruct the shared key differences and the head-specific queries. Recheck the clean scores, then evaluate on untouched prompts. Actual key and value sharing requires a separate value test. A low log-odds error alone cannot certify downstream behavior.

This model fixes physical additive variance independently of the chosen factorization. A quantizer whose noise scales with activation size, a restricted rotary embedding, a non-product task grid, a learned value path or queries altered by earlier layers can change the answer. A successful finite-table construction is a target for an architecture and a diagnostic on a calibration set. It supplies no guarantee about learning dynamics, next-token loss, generalization or runtime.

## 6. Sources and scope of the contribution

- [Hackbusch and Kühn](https://doi.org/10.1007/s00041-009-9094-9) and [Grasedyck](https://doi.org/10.1137/090764189) establish hierarchical tensor representations and nested singular spaces. [Appuswamy et al.](https://arxiv.org/abs/0912.2820) study what cuts must distinguish in network computation. The linear rank constraint here comes from bilinear continuation.
- [Zhang and Solomonik](https://arxiv.org/abs/2001.01191) analyze perturbations of tensor-network sites and conditioning. Here the random variables enter **messages** at every nonroot node, at fixed variance, with bounds on clean message power. Orthogonality, minimum-norm linear solves, convexity and second-moment propagation are standard tools.
- [Hein, Eisert and Briegel](https://arxiv.org/abs/quant-ph/0307130) and [Van den Nest et al.](https://arxiv.org/abs/quant-ph/0608060) connect graph states, binary cut ranks, Schmidt spectra and tree representations. The graph calculation above is included to make the example self-contained.
- [Vaswani et al.](https://arxiv.org/abs/1706.03762), [Shazeer](https://arxiv.org/abs/1911.02150), [Ainslie et al.](https://arxiv.org/abs/2305.13245) and [Cordonnier, Loukas and Jaggi](https://arxiv.org/abs/2006.16362) give the attention, sharing and factorization context. [QServe](https://arxiv.org/abs/2405.04532) applies equivalent query and key rescalings under practical quantization constraints. [O'Neill et al.](https://arxiv.org/abs/2601.11471) study low-rank sharing with head-specific components.
- [Hastie, Mazumder, Lee and Zadeh, Theorem 1 and Lemma 1](https://arxiv.org/abs/1410.2596) give the factor penalty identity and rank-constrained soft thresholding underlying §5.

The contributions proposed here are the simultaneous finite-noise optimum and inverse audit under the specified tree model, its sibling criterion, the exact wiring laws and the shared-key equality test for noisy counterfactual margins. We make no priority claim for the component methods or for the first appearance of these combinations.

Run `python check_selectivity.py` with Python 3.10+ and NumPy 1.24+. The script checks all $2^{11}$ noise signs per input of a weighted example, the convex gap, the two-output rotation, all 15 four-leaf trees, 896 graph cuts, the matching recurrence and the shared-key formulas. It checks all 10,395 seven-leaf trees at two variances and rational inequalities for arm lengths 6 through 50. The main proofs are written arguments. These synthetic checks are neither proof-assistant verification nor a trained-model experiment.
