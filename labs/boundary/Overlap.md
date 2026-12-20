# When must a network carry the input and choose a source?

*Hidden Information · Chapter 15 companion · 20 December 2026*

[Read the chapter](https://localsymmetry.github.io/hidden-information-book/ch15.html#can-a-task-force-a-residual-stream) · [Run the experiment](https://localsymmetry.github.io/hidden-information-book/labs/overlap.html) · [Composition on general graphs](Channels.md) · [Checks](check_overlap.py) · [What happens if the paths are not given?](Cells.md)

Imagine a reader looking at the final answer to a task. Which parts of the computation could the reader infer, even without the weights? We give a task where the answer determines the shared map and what each small branch carries. We then ask how much the answer changes when messages travel along overlapping paths.

The hypotheses change between sections. Sections 1–2 concern a common function plus one small branch per command. Section 3 allows an arbitrary tied block with an exposed state. Sections 4–6 concern the timing and accuracy of an addressed write. The two noise models used below and in the [preceding chapter note](Selectivity.md) differ. Here an adversary can choose any error inside a specified ball. The earlier calculation averages independent centered disturbances.

## 1. A task that identifies both branches

Take $n\ge3$ independent blocks of $r\ge1$ real coordinates each. Write $x=(x_1,\ldots,x_n)$, $P_i x=\iota_i x_i$ where $\iota_i$ inserts a block with zeros elsewhere. Command $i$ asks to double block $i$ and leave the others alone. Allow the full space or a product of open balls about zero. Assume

$$
x+P_i x=H(x)+D_i(E_i(x)),\qquad E_i(x)\in\mathbb R^r.
$$

The shared function $H$ can be arbitrary. Each encoder $E_i$ is continuous and can inspect **all** the blocks. The decoders $D_i$ are arbitrary. Only the sum, the common path and the branch budget are given. We have not assumed a linear skip, a projection, a dot product or even differentiability.

### Theorem A. The forced computation

There is a single constant $b$ such that

$$
H(x)=x+b,\qquad E_i(x)=e_i(x_i),\qquad
D_i(e_i(z))=\iota_i z-b,
$$

where $e_i$ is an injective continuous change of coordinates with a continuous inverse on its image. With $H(0)=0$ the common computation is exactly the identity.

**Proof.** Subtract any two commands. The pair of messages $(E_i,E_j)$ determines $(x_i,x_j)$ by reading blocks $i,j$ of the difference. Fix the remaining blocks. This slice of the pair encoder is a continuous injection between spaces of the same dimension $2r$. By invariance of domain its image is open and the map has a continuous inverse there.

Now vary just the other blocks slightly. The new code lies in the open image of the original slice. Its point of origin in that slice has to be the original $(x_i,x_j)$, since that pair is determined by the code. Thus the code stayed exactly fixed. A locally constant map on the connected set of remaining settings is constant. This proves that the two codes depend only on the two indicated blocks.

For a given $i$ use two different partners $j,k$. The code $E_i$ depends only on $(x_i,x_j)$ and only on $(x_i,x_k)$. The domain is a product, so it depends only on $x_i$. Now $H(x)-x=P_i x-D_i(E_i(x))$ depends only on block $i$ for every $i$. It is constant. The displayed formula forces injectivity of $e_i$, and invariance of domain gives the inverse. $\square$

This proves an identity **function** on an actual shared path. An implementation might evaluate that identity through many operations. The additive split is an architectural hypothesis. With an unrestricted command-dependent network the input-output table cannot identify a particular wire.

**Why three?** With two blocks take $H(x)=2x$. Command 1 subtracts block 2, and command 2 subtracts block 1. Each branch fits the same budget and reads the opposite address. There is no way to choose between this implementation and the obvious one from those two clean tasks.

**What if a branch is an attention head?** For this corollary take the same domain in every block, either the whole space or a common open ball. Suppose the code is a raw convex combination of the blocks. On consensus inputs $(z,\ldots,z)$ every mixture equals $z$. Since $E_i(x)=e_i(x_i)$, we obtain $E_i(x)=x_i$ everywhere. At inputs where $x_i$ is outside the convex hull of all other blocks, every unit of weight must be on $i$. Finite softmax logits give strictly positive weights to the other unmasked blocks and cannot be exact on this example. If a target is itself a mixture of the others, the coefficients can be ambiguous. In particular, identifying a retrieved vector does not generally identify an attention map.

### A quantitative version

Use the product of closed unit Euclidean balls, the maximum of block norms on inputs and Euclidean norm on outputs. Assume uniform error at most $\varepsilon<1/2$ on each command. Suppose $X=H-\mathrm{id}$ is $L$-Lipschitz between these norms and $H(0)=0$. Then

$$
\sup_x\|H(x)-x\|_2\le (12+14L)\varepsilon .
$$

The estimate is conservative. It needs no Lipschitz bound on the encoders or decoders beyond continuity of the encoders.

**Proof.** Compare $x,y$ agreeing on blocks $i,j$ inside the shrunken product of radius $1-\rho$, with $2\varepsilon<\rho<1$. Let $z(s)$ trace the segment from $x$ to $y$ for $-1\le s\le1$. On the boundary of the cylinder $[-1,1]\times B^{2r}_\rho$ consider the pair code at $z(s)+u$, where $u$ lives in blocks $i,j$. This boundary is an antipodal sphere by radial rescaling. Borsuk–Ulam gives equal pair codes at $z(s)+u$ and $z(-s)-u$.

Subtract the two command differences at these points. The shared function cancels. The target differences change by a vector of length $2\|u\|_2$ and four output errors have combined length at most $4\varepsilon$. Thus $\|u\|_2\le 2\varepsilon<\rho$, so the collision is on the end caps of the cylinder.

Average the two command equations at each end and subtract. The pair codes agree, and the average target correction changes by $u$. Therefore $\|X(x+u)-X(y-u)\|_2\le 2\varepsilon+\|u\|_2\le4\varepsilon$ after possibly exchanging the ends. Lipschitz continuity gives $\|X(x)-X(y)\|_2\le (4+4L)\varepsilon$.

One can reach zero in three such moves. First clear every block except 1 and 2, then clear 1 while retaining 2 and 3, then clear 2 while retaining 1 and 3. Shrinking an arbitrary starting point costs at most $L\rho$. Let $\rho$ decrease to $2\varepsilon$. $\square$

For a convex code, compare $x$ with the consensus input whose blocks all equal $E_i(x)$. They have identical code. Subtracting their equations gives

$$
\|E_i(x)-x_i\|_2\le 2(13+14L)\varepsilon .
$$

If the target block is a unit vector and all the others are its negative, the weight missing from the target is at most $(13+14L)\varepsilon$. This is an implication for one stress test, and can be vacuous for large errors.

## 2. Which three linear tasks identify a common function?

Let $A_1,A_2,A_3$ be real matrices with the same positive dimensions. Assume at least one fit

$$
A_i x=H(x)+D_i(E_i(x)),\qquad H(0)=0,\quad E_i:\Omega\to\mathbb R^r
$$

on all of input space or the open unit ball, with $r\ge1$. Again only $E_i$ must be continuous. Write $\Delta_{ij}=A_i-A_j$ and use horizontal concatenation of matrices.

### Theorem B. An observable test

The anchored common function is unique exactly when

$$
\begin{aligned}
\operatorname{rank}\Delta_{ij}&=2r\quad (i<j),\\
\max\{\operatorname{rank}[\Delta_{12}\ \Delta_{13}],
\operatorname{rank}[\Delta_{12}^\top\ \Delta_{13}^\top]\}&=3r .
\end{aligned}
$$

If unique, the common function is linear. The criterion assumes feasibility. A practical calculation may check the candidate by computing the residual ranks.

**Proof of sufficiency.** On each saturated pair the argument of §1 applies to any affine slice complementary to $\ker\Delta_{ij}$. The pair code determines $\Delta_{ij}x$, its image is open and connected, and the pair code is constant on every fiber of $\Delta_{ij}$ by the same local argument and convexity of the domain.

Let $U_{ij}$ be the column space of $\Delta_{ij}$. Suppose first the concatenated column rank is $3r$. The intersection $U_{12}\cap U_{13}$ has dimension $r$. The same is true for either other pair of these spaces because their pairwise sums coincide. We need to see that the intersection of **all three** is zero.

For this step use the code structure. On the open pair image, changing just the first code varies its decoder through differences in $U_{ij}$. Projecting onto $U_{ij}^{\perp}$ gives the same value on the first and second decoder, so that value is locally constant. Connectedness makes it globally constant, and the anchor makes it zero. Each decoder output therefore belongs to both incident column spaces. Let $W_i=\operatorname{span}D_i(E_i(\Omega))$ use only outputs on realized codes. Then $\dim W_i\le r$ and $U_{ij}\subseteq W_i+W_j$. Since the three $U_{ij}$ together span dimension $3r$, the $W_i$ have dimension $r$ and form a direct sum. In particular $U_{ij}=W_i\oplus W_j$ and their triple intersection is zero. With $Q_{ij}$ the orthogonal projection onto $U_{ij}^\perp$, every fit has

$$
H(x)=\left(\sum_{i<j}Q_{ij}\right)^{-1}
\left(\sum_{i<j} Q_{ij}A_i\right)x.
$$

For the concatenated row rank case, each decoder composition $F_i=D_i\circ E_i$ is invariant under moves along either incident pair kernel. Consequently it is locally invariant along their sum, hence constant along every connected slice parallel to that sum. Thus it factors through the intersection of the two incident row spaces, of dimension $r$. The row space of $\Delta_{ij}$ lies in the sum of the two corresponding intersections, since $\Delta_{ij}x=F_i(x)-F_j(x)$ vanishes on their common annihilator. As above this gives a direct sum of three $r$-spaces and zero triple intersection of pair row spaces. The three pair kernels therefore span the domain. For any two feasible common functions their difference is constant along each kernel, since for a kernel move $v$ the change in $H$ is $A_i v$. Successive sufficiently small moves give local constancy. Connectedness and anchoring give uniqueness.

**Why uniqueness implies linearity.** If $H$ is unique then $[H(t+a x)-H(t)]/a$ must equal $H(x)$ whenever $a\ne0$ and the affine change sends the domain into itself. Indeed, apply that change to each code and subtract the appropriate constant from its decoder before rescaling. On the whole space this gives additivity and real homogeneity. On the open ball first take $t=0$ to obtain homogeneity for contractions, then take $t$ and $a$ small to obtain local additivity. Contraction extends the resulting linear formula throughout the ball.

**Proof of necessity.** Write the unique function as $Sx$ and put $B_i=A_i-S$. Each $B_i$ has rank at most $r$. Otherwise restricting its encoder to a slice of dimension $r+1$ on which $B_i$ is injective contradicts invariance of domain after padding the code with a zero. Conversely any matrix of rank at most $r$ admits such a branch by factorization.

We show that failure of the rank tests permits a nonzero real matrix $X$ with $\operatorname{rank}(B_i+X)\le r$ for all $i$. Then $S-X$ gives a second base. If at most two $B_i$ have rank $r$, a rank-one shift can take its column direction from one saturated matrix and its row direction from the other. Unneeded directions can be chosen arbitrarily. If all three are saturated but a difference has rank below $2r$, the corresponding two matrices share a nonzero column direction or row direction. Otherwise their difference factors through two full-rank concatenations and has rank $2r$. Take the common direction for the shift and its opposite factor from the third matrix.

It remains to treat saturated pair differences with both triple sums deficient. Factor $B_i=U_i V_i^\top$ with $r$ columns on each side. Every pair of $U_i$ has independent combined columns, and likewise for $V_i$. The column and row sums of the differences are now the triple sums for the two factors. Hence there exist nontrivial relations

$$
\sum_i U_i a_i=0,\qquad \sum_i V_i b_i=0 .
$$

Every term is nonzero. Let $U=[U_1a_1\ U_2a_2]$, $V=[V_1b_1\ V_2b_2]$, and $w_1=e_1,w_2=e_2,w_3=-e_1-e_2$ in two dimensions. Choose an invertible real $2\times2$ matrix $M$ satisfying $w_i^\top M w_i=-a_i^\top b_i$. These three equations fix its symmetric part. A sufficiently large skew-symmetric part makes it invertible.

Set $X=UM^{-1}V^\top$. This has rank two. Write $L_i=[U_i\ U]$, $R_i=[V_i\ V]$ and $C=\operatorname{diag}(I_r,M^{-1})$. Each outside matrix has rank $r+1$, with respective kernels spanned by $(-a_i,w_i)$ and $(-b_i,w_i)$. The image of $CR_i^\top$ contains the kernel of $L_i$ because

$$
(-b_i,w_i)^\top C^{-1}(-a_i,w_i)=b_i^\top a_i+w_i^\top M w_i=0 .
$$

Here the ordered pairs denote stacked columns. Thus $B_i+X=L_i C R_i^\top$ has rank $r$, giving the alternative. $\square$

The sample calculation `skip_estimate` also works in the row case by transposing the data once linearity is known. The distinction between two and three tasks has an important antecedent in the linear positive-semidefinite adapter model of [Block et al., Theorem 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/369d5d79908d1f7d4b4ac42e68037a13-Paper-Conference.pdf). Here we allow continuous nonlinear encoders and characterize all feasible triples over the reals.

## 3. Can a task force an additive update without assuming a skip?

A different set of constraints gives a positive answer. Assume a block $T_a$ takes an exposed state $x\in\mathbb R^d$ and a command $a$ whose intended increment is $v(a)$. Use the same block at each of $L\ge2$ positions. Every real increment is available through a family of commands $a(z)$ with $v(a(z))=z$ and $T_{a(z)}(x)$ continuous in $z$ for fixed $x$. There are no other persistent state variables or changes of coordinates at the endpoints. Suppose, uniformly over all initial states and all words of this one length,

$$
\left\|T_{a_L}\cdots T_{a_1}(x)-x-\sum_{i=1}^L v(a_i)\right\|\le\varepsilon .
$$

### Theorem C. A sharp consequence of overlapping words

Every one-step error $h=T_a(x)-x-v(a)$ satisfies

$$
\|h\|\le
\begin{cases}
3\varepsilon/2 & L=2,\\
\varepsilon & L\ge3.
\end{cases}
$$

Thus an exact task forces the block to implement $x\mapsto x+v(a)$ itself. In particular one may take $a$ to contain an address, a list of arbitrary packets and a sign, with $v(a)=\sigma v_j$. Set every packet equal to $z$ and the sign positive for the required family.

**Proof.** We use the elementary consequence of Brouwer's fixed point theorem that a continuous map a bounded distance from a translation of the identity is onto. To hit a target, subtract the bounded deviation from the desired translated input and apply the fixed point theorem on the corresponding closed ball.

Fix any first transition and any desired starting state for a last transition. Insert $L-1$ middle commands, all neutral except for a freely varying increment on the final middle command. The first $L$ steps, as a function of this increment, are within $\varepsilon$ of a translation. We can therefore hit the prescribed starting state exactly. Subtract the errors of the first and last length-$L$ windows. The overlapping $L-1$ errors cancel. Any two one-step errors differ by at most $2\varepsilon$.

Start any length-$L$ word with the transition of interest. Its error sum is bounded by $\varepsilon$, and each of the other $L-1$ errors differs from the first by at most $2\varepsilon$. This yields $(2-1/L)\varepsilon$ for every step. In particular the one-step map from the free increment to the next state is itself onto.

For $L\ge3$, take an edge $x\to y$ with error $h$, a return $y\to x$ with error $c$ and a loop at $x$ with error $t$. The following are sums from three legal walks, with loops inserted at $x$,

$$
A=h+(L-1)t,\quad B=2h+c+(L-3)t,\quad C=c+(L-1)t.
$$

Now $Lh=A+(L-1)(B-C)/2$. The bound follows. $\square$

**Sharpness.** For $\varepsilon>0$ fix a unit vector $e$, and a scalar function $\phi$ taking both endpoints of $[0,1]$ and having Lipschitz constant less than $1/(2\varepsilon)$. Use $y=x+v(a)+h(x,y)$. If $L\ge3$, take $h(x,y)=\varepsilon(\phi(y)-\phi(x))e$. If $L=2$, take $h(x,y)=\varepsilon[2(1-\phi(x))\phi(y)-1/2]e$. These equations define continuous updates in the free increment by contraction. Any desired transition is attainable by choosing its increment. The first construction telescopes. For two transitions use $0\le(1-u)v+(1-v)w\le1$ on the unit interval. The extremal one-step errors attain both constants.

A bounded training set, fixed initial state, hidden clock or untied blocks do not meet these hypotheses. With untied blocks one can insert any invertible coordinate change and undo it at the next stage. The theorem identifies the exposed update law. The internal implementation of addition remains free.

## 4. What must survive until a late decision?

Let $x$ be the old register, $v_1,\ldots,v_n$ candidate packets, all in $\mathbb R^d$. The task is

$$
y=x+\sigma v_j,\qquad \sigma\in\{-1,+1\}.
$$

The input disappears at a cut. The state crossing it includes every skip, cache, live input and unfinished computation still available to the decoder. Suppose only a cell $C$ containing $j$ is known before the cut. The actual address within the cell and the sign are available afterward. Assume all combinations of packets and old register are possible.

**Exact width.** Write $k=|C|$. For a continuous encoder the minimum width is $(k+1)d$. Indeed, run both sign choices from the same state for each address. Half the sum gives $x$ and half the difference gives $v_j$. Thus the state determines $(x,v_C)$. Invariance of domain on fixed-distractor slices gives the bound, and storing exactly these blocks attains it. At equality, the slice argument of §1 forces independence from all other packets and an invertible continuous recoding of these required blocks, for each cell. If the decoder receives just a local index, enumerate each cell consistently and place its blocks in that order.

On closed unit balls, even uniform error strictly below one needs this width. On the boundary of the product of the $(k+1)$ balls, a smaller continuous encoder identifies two antipodal inputs by Borsuk–Ulam. For one of the requested outputs the target has norm at least one, since $\max_\pm\|x\pm v_j\|\ge\max(\|x\|,\|v_j\|)$. The two opposite answers cannot both be approximated with error below one. This is the classical nonlinear-width argument used by [DeVore, Howard and Micchelli](https://gwern.net/doc/cs/algorithm/1989-devore.pdf).

With $b$ early **address** bits chosen as a function of $j$ alone, an even partition gives optimal worst width $d(1+\lceil n/2^b\rceil)$. A full early address costs $2d$. If both address and sign arrive early, computing the answer before the cut costs only $d$. Conversely a query-blind memory must retain all $n+1$ blocks. The task therefore forces some address-dependent selection before a narrow cut. A multiplexer is sufficient. Nothing in this counting argument dictates softmax.

**A precise bypass cost.** Suppose $Sx$ bypasses the cut for a fixed linear $S$ and the output is $Sx+D_{j,\sigma}(h)$. With Euclidean unit balls, a continuous branch of width $kd+s$, $0\le s\le d$, has optimal worst error

$$
\min\{1,\sigma_{s+1}(I-S)\},
$$

with missing singular values zero. Store the packets and the top $s$ terms of the residual map, or store the old register alone and guess zero for the selected packet. For the lower bound when $s<d$, restrict $x$ to the first $s+1$ right singular directions. On the product boundary with the $k$ packets, two antipodes share a code. The residual targets $(I-S)x\pm v_j$ have opposite values at the two points. The same norm inequality gives the bound. In particular at $s=0$, exact recovery forces $S=I$.

## 5. A composition law for shared paths

At fixed address, let the available reads be

$$
Y=C V+B e ,
$$

where the rows of $V$ are packets and the rows of $e$ are primitive disturbances, each in the closed unit ball of the same finite-dimensional real normed space. All row combinations are possible. Scalar coefficients act on whole vectors. The columns of $B$ include the error radii. Reusing the same noise draw means reusing its column. No probabilistic assumption is needed.

This form covers linear acyclic networks with arbitrary sharing, gains and signs. At each node keep one row of coefficients on the **original** packets and disturbances. Add the incoming rows with the local weights, then add the direct injections. If $W$ is strictly lower triangular in topological order and $J$ contains direct injections, the whole table is

$$
F=(I-W)^{-1}J=(I+W+\cdots+W^{N-1})J .
$$

Forward substitution suffices. This sums all paths from each primitive before measuring their effect. A copied value has one column even if it reaches the answer along a million paths. The routine `carry_columns` implements this operation.

### Theorem D. Exact worst-case recovery

Suppose the final computation is $S(x)+D_{j,\sigma}(Y)$ where the branch sees no other information about $x$, the matrix pair is fixed for this address, and the old register varies independently over a compact set. For any bounded $S$ let

$$
\rho(S)=\inf_b\sup_x\|x-S(x)-b\| .
$$

The smallest possible worst output error for that address over **all** decoders is $\rho(S)+\beta_j$, where

$$
\begin{aligned}
\beta_j
&=\min_c \big(\|e_j-C^\top c\|_1+\|B^\top c\|_1\big)\\
&=\max_{Cu+Bw=0,\ \|u\|_\infty,\|w\|_\infty\le1} u_j .
\end{aligned}
$$

Here $e_j$ is the standard coordinate vector. The second line works with scalar variables. These linear programs give both a reader and an input collision proving optimality.

**Proof.** The two lines are primal and dual by ordinary finite-dimensional linear programming. Choose a center $b$ of the bounded residual set and output $S(x)+b+\sigma c^\top Y$. The triangle inequality proves the upper bound. For the lower bound take a maximizing scalar pair $u,w$. Multiply each of its entries by the same arbitrary unit vector. All observations vanish, while the selected packet ranges over all directions at radius $\beta_j$. At this one observation the decoder must commit to a single value for each sign. Taking the worst direction and then the worst $x$ costs at least $\rho(S)+\beta_j$. $\square$

The linear optimal recovery principle here is classical, see [Foucart](https://arxiv.org/abs/2512.20826). The scalar LP also solves this vector case because the same collinear witness works in every direction. It would need modification for general matrix-valued edge weights.

**Where sharing changes the answer.** For two packets use the two reads with target weights $3/4$ and $1/4$ and the complementary distractor weights. The exact reader has coefficients $(3/2,-1/2)$. With two separate disturbances of radius $0.05$, optimal worst error is $0.10$. If the very same disturbance is added to both reads, the two coefficients combine to one and the cost is $0.05$. Both lower bounds are witnessed by the second LP. A separate error budget for each drawn path would give the wrong result.

## 6. What a bounded attention budget forces

Now permit adaptive weights. For each address a head returns

$$
Y_h=\sum_{\ell=1}^n \alpha_{h\ell}(x,V,j)v_\ell+e_h,\qquad
\|e_h\|\le\eta .
$$

All packets range independently over the entire closed unit ball. The old register is independent as in §5. Weights can depend continuously on all payloads and the old register. Each head uses softmax with logit span at most $L\ge0$ before the sign is known. The decoder sees the noisy head outputs, address and sign. The shared term $S(x)$ enters additively. The values here are the raw packets. Unrestricted amplification before noise, access to attention weights at the decoder, a mask selecting just the answer, or another side channel changes the problem.

Put $R=\exp L$, and

$$
A=\frac{R}{R+n-1},\qquad B=\frac{1}{1+(n-1)R}.
$$

For $n\ge2$, every target weight lies in $[B,A]$. Either endpoint is attained by putting the target at one end of the logit interval and all distractors at the other.

### Theorem E. Exact minimax law, including adaptive pooling

Over all such heads and decoders the best worst-case error is $\rho(S)$ plus the corresponding entry below.

| Available readings | Optimal extra error |
| --- | --- |
| One | $\min\{1,(1-A+\eta)/A\}$ |
| Two or more, $L>0$ | $\min\{1,\eta(2-A-B)/(A-B)\}$ |
| Any number, $L=0$ | $1$ |

The claim concerns separately bounded worst-case disturbances, one per head. At a fixed range and radius no third head can improve this minimax value. Average independent errors can give a different answer.

**One head.** Let $t$ be the first entry. For each $x$ and unit direction $u$, set $v_j=tu$ and all distractors to $su$. Sweep $s$ from $-1$ to zero. The scalar coefficient of the clean observation starts at most $At-(1-A)\le\eta$ and ends nonnegative. Continuity gives an observation that noise can move to zero. The collision argument of §5 yields $\rho(S)+t$. Conversely take the fixed $A$-head with equal distractor weights. Divide by $A$ or ignore the read, whichever is better, and add a center of the skip defect.

**Two or more heads.** For $L>0$ define

$$
\kappa=\frac{A-B}{2-A-B},\qquad
\lambda=\frac{A+B}{2-A-B},\qquad
t=\min\{1,\eta/\kappa\}.
$$

We have $\lambda\le1$ since $A+B\le1$. Use target $tu$ and identical distractors $-\lambda tu$. For every possible target weight in $[B,A]$ the observation before noise lies between $-\kappa tu$ and $\kappa tu$ on this line. Noise can erase all observations, even with arbitrarily many adaptive heads. This lower bound does not need continuity.

For the matching construction use the extreme high and low target weights with uniform distractors within each head. Read

$$
\widehat v_j=\frac{(1-B)Y_A-(1-A)Y_B}{A-B}.
$$

The distractor average cancels exactly and the worst noise amplification is $1/\kappa$. Return zero instead if the error bound exceeds one. When $L=0$ every head is the same uniform average, and opposite unit targets can both give zero average. $\square$

**One shared disturbance.** If exactly the same additive vector hits both heads, the two coefficients sum to one. With positive span the optimal extra error becomes $\min(1,\eta)$. The upper bound follows by the same cancellation or ignoring both heads. For the reverse inequality set every packet to the same arbitrary vector of length $\min(1,\eta)$ and erase it with the common disturbance. At zero span the target can still be hidden in a uniform average.

**When do optimal heads actually have to specialize?** Suppose $S(x)=x$, $0<\eta<\kappa$, and the finite collection of heads is continuous. On every extremal input just constructed, an optimal system has at least one head at $A$ and another at $B$. Indeed the decoder at the all-zero observation is forced to return zero correction, because every target direction at radius $t$ is feasible there. If no head reached $A$, increase the target coefficient slightly while fixing distractors. All upper inequalities retain slack by continuity, and the lower inequalities hold by the global bound $B$. If none reached $B$, increase the target coefficient by a small $\delta$ and decrease the common distractor coefficient by $A\delta/(1-A)$. The upper inequalities hold by the global bound $A$ and the lower ones retain slack. In both cases the perturbed vectors are allowed since $t<1$. A target longer than $t$ can still give all-zero observations, a contradiction. At either endpoint the span is saturated and every distractor logit equals the opposite endpoint. This is an input-specific weight prediction. It need not hold at other prompts.

### What if heads have different budgets?

Give head $h$ its own $A_h,B_h$ from its logit span and radius $\eta_h$. The optimal increment error is the least of

$$
1,\qquad
\frac{1-A_h+\eta_h}{A_h},\qquad
\frac{(1-B_k)\eta_h+(1-A_h)\eta_k}{A_h-B_k}
\quad(h\ne k,\ A_h>B_k)
$$

over the indicated heads. Every expression is attainable as an upper bound using no read, one high read or a high and a low read.

For the lower bound call this least value $t$. Put the target at $tu$ and all distractors at $su$. The interval that guarantees head $h$ can be erased at **any** weight is

$$
l_h=\frac{-\eta_h-B_ht}{1-B_h}\le s\le
u_h=\frac{\eta_h-A_ht}{1-A_h}.
$$

We have $l_h\le0$, $u_h\ge-1$ and $l_h\le u_k$ for distinct heads by the pair bounds (automatic if $A_k\le B_h$). If all intervals are nonempty they therefore intersect in $[-1,0]$. Otherwise exactly one has $u_h<l_h$. Every other head tolerates the whole interval $[u_h,l_h]\subset[-1,0]$. At its left endpoint the exceptional head reads at most $\eta_h$ in scalar units, and at the right endpoint at least $-\eta_h$. Continuity lets the adversary erase it too.

**Practical limit.** The head model gives free choice of bounded logits at each address. Factored queries and keys, tied projections, value transforms, finite precision and the empirical distribution of errors can all restrict the implementation or change its optimality criterion. For a trained model this is a controlled intervention to run, not a prediction of its benchmark score.

## Sources and replication

- [He et al.](https://arxiv.org/abs/1512.03385) and their [identity mapping study](https://arxiv.org/abs/1603.05027) motivate the residual question. [Block et al.](https://arxiv.org/abs/2410.22264) prove a three-task identification result in a structured linear model. We use a different function class and give necessary and sufficient rank conditions for feasible triples.
- [Vaswani et al.](https://arxiv.org/abs/1706.03762) give scaled dot-product attention. [Bhattamishra et al.](https://arxiv.org/abs/2406.09347) and [Kozachinskiy, Opazo and Urrutia](https://arxiv.org/abs/2607.22361) analyze indexing under different resource models. [Ran-Milo](https://arxiv.org/abs/2603.11487) studies a trigger task forcing an attention sink within a specified architecture. [Guo et al., Lemma 9](https://arxiv.org/abs/2612.03155) study fixed-coefficient retrieval over permutations. None of those models is assumed interchangeable with §§1–6.
- Subtractive attention has clear precedents. [Ye et al., Differential Transformer](https://arxiv.org/abs/2410.05258) subtract two softmax maps to cancel unwanted context. [Lu et al., ZeroS](https://papers.nips.cc/paper_files/paper/2025/file/1363163299a172662dcf0c0f9932acf6-Paper-Conference.pdf) study signed, zero-sum linear attention. Our two coefficients sum to one. The result here is the minimax cost and endpoint necessity in the specific bounded observation model.
- The arguments use [invariance of domain and degree](https://people.math.ethz.ch/~salamon/PREPRINTS/difftop.pdf), [Borsuk–Ulam](https://www.cs.princeton.edu/courses/archive/spr05/cos598B/lec13.pdf), the manifold-width obstruction cited above and linear optimal recovery. These ingredients have substantial prior literature.
- The proposed contributions are the joint branch classification and stability estimate, the continuous-encoder three-task criterion, the fixed-length update law and the minimax and saturation calculations for adaptive mixtures. Historical priority is unconfirmed.

Run `python check_overlap.py` with Python 3.10+, NumPy and SciPy. The [script](check_overlap.py) compares two optimization problems on overlapping graphs, checks the head designs, optimizes finite transition walks, recovers shared linear maps and exhibits the exceptional rank-two shift. The [second note](Channels.md) contains the graph and width proofs. These are written mathematical arguments with synthetic computational checks. There is no claim of proof-assistant verification or a trained-model improvement.
