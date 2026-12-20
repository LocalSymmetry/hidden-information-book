# Can extra cells make adaptive reads more powerful?

*Technical supplement to [What can the task tell us about the wiring?](Cells.md), §3*

The short proof in [§1](Cells.md) relies on minimum total storage. When there are spare cells a deterministic reader really can switch which cells it reads. Here we ask a different question. **Does this ever make a linear task feasible at its exact read budget when no fixed linear solution exists?**

## The claim and its scope

The input lies in a nonempty open set in $\mathbb R^m$. A finite bank stores continuous real-valued functions of that input, grouped into cells with positive integer widths. For each of finitely many requests $q$, a deterministic algorithm must return $M_q x$ exactly. Its only access to the input is through whole cells it chooses sequentially, with total width at most $r_q=\operatorname{rank} M_q$. The next choice and the final decoding rule can be arbitrary functions of the transcript. The list of possible cells is fixed in advance. Repeated reads can be cached. Ignore rank-zero requests.

**Proposition.** There exists a possibly different **linear** storage map with the same cell widths and one fixed read set per request satisfying these budgets. In fact the read sets may each be chosen from transcripts the original reader takes somewhere. They need not occur at one common input. Proposition 2 of [Cells.md](Cells.md) then supplies the rank test and the construction.

There is no claim that a fixed plan works globally on the original storage. Store

$$
(x,\ y+\max(-x,0)z,\ y+\max(x,0)z,\ z).
$$

For $(x,y)$, read the first cell and then the second if $x\ge0$, the third otherwise. For $z$, use the fourth. Any pair recovering $(x,y)$ needs the first cell, as the slice $z=0$ shows. The second and third each fail on a half-space when $z$ varies, and the fourth misses $y$. A replacement storing $(x,y,0,z)$ works.

**Smooth shortcut.** When storage is continuously differentiable, take the derivative at a point of simultaneous local constant rank for all cell subsets. This is the short argument at the end of [§3](Cells.md). The rest of this supplement addresses continuous storage. We give the details because simply taking a region on which all the algorithm's choices are constant would require regularity we have not assumed.

## 1. A cutting argument

Use relative Čech cohomology of compact metric pairs with coefficients in $\mathbb F_2$, denoted $H^j(K,L)$. We need continuity for nested compact pairs, homotopy invariance and the natural Mayer–Vietoris sequence for a finite closed cover by two pieces with their induced subpairs. See [continuity, Theorem 2.5](https://arxiv.org/pdf/1703.02350#page=5) and [MIT Lecture 35, Corollary 35.9](https://ocw.mit.edu/courses/18-905-algebraic-topology-i-fall-2016/cb579facb5a766a18d45a63b1ca7915d_MIT18_905F16_lec35.pdf#page=3). The relative version also follows by adjoining a disjoint basepoint and collapsing $L$ with that point, using reduced cohomology. Compact cubes relative to their boundaries have the ordinary top class.

Let $f:K\to\mathbb R$ be continuous and $K_t=f^{-1}(t)$, $L_t=K_t\cap L$. If a class $\alpha\in H^j(K,L)$ restricts to zero at each level, then it vanishes on some thin closed slab about each level by continuity. Partition a compact interval enclosing the range into finitely many closed subintervals so that the class vanishes on the preimage of each. This uses a finite open subcover and a Lebesgue number.

Take the union of the even slabs and the union of the odd slabs. On each union the class vanishes, since the pieces of a given parity are disjoint compact sets. Their intersection is a finite disjoint union of the internal cut levels. Mayer–Vietoris gives

$$
\alpha=\sum_t \delta_t\beta_t,\qquad
\beta_t\in H^{j-1}(K_t,L_t),
$$

for $j\ge1$. Here $\delta_t$ means inclusion of that summand followed by the connecting map for this particular partition. Using the same cuts after a continuous pullback makes these maps natural. If all level groups vanish above degree $s$, the whole pair vanishes above $s+1$.

**Consequence.** Suppose a decision procedure on $K$ has at most $s$ sequential continuous scalar measurements, chosen from prior outcomes. Suppose the induced pair on every terminal transcript has zero groups in all positive degrees. Then $H^j(K,L)=0$ for $j>s$. Indeed apply induction after the first scalar is fixed and use the last sentence of the cutting argument. A fixed attained transcript, including all exact measured values, cuts out a finite intersection of closed level sets by determinism. Thus its set is compact. No continuity of the choices between levels is used. In particular any compact pair inside $\mathbb R^t$ has zero groups above $t$ by reading its coordinates. The elementary base case for a compact subset of a real interval with empty relative part also follows by writing it as a nested intersection of finite unions of closed intervals. If the relative part is the entire subset, all groups vanish.

## 2. A nuisance direction costs a measurement

For a compact pair $(Z,L)$ let $g$ be continuous on $Z\times[0,1]$ with $g(p,0)<t<g(p,1)$ throughout $Z$. Put $Y=g^{-1}(t)$ and $L_Y=Y\cap(L\times[0,1])$. Projection onto $Z$ induces an **injection**

$$
H^s(Z,L)\longrightarrow H^s(Y,L_Y).
$$

If a class vanished after pullback to the level, its pullback on $g\le t$ and the zero class on $g\ge t$ would agree on the intersection. Relative Mayer–Vietoris would glue them to a class on the full cylinder. Its restrictions at the two ends would be the original class and zero, contradicting homotopy invariance unless the original class were zero.

Now suppose the rest of an algorithm on this cylinder must recover $p$ exactly with $s$ scalar measurements and the first one is $g$. If $H^s(Z,L)\ne0$ this is impossible. After the measurement equals $t$, at most $s-1$ remain. Each terminal set in $Y$ lies over a single $p$, hence is a compact subset of an interval with induced relative part either empty or the entire subset. The consequence of §1 forces $H^s(Y,L_Y)=0$, contradicting the injection.

## 3. Finding an informative transcript

Shrink the original input region to a common open ball $V$ for all requests and all stored scalars. For each pair of a request and a stored scalar in turn, restrict to a smaller open ball on which the scalar depends only on the requested observation, if any such ball exists. At the end each pair either has that dependence throughout $V$ or fails it on every nonempty open subregion. The first case will be called invariant for that request. Finiteness of both lists is used here.

Fix a request and write $r=r_q$. Take linear coordinates $(p,u)$ on inputs, with $p\in\mathbb R^r$ the independent target coordinates. Work in a small product box inside $V$. For each noninvariant scalar, the set of $p$ for which the scalar varies as $u$ varies in this box is open and dense in the base box. Otherwise there would be an open subbox of invariance. Take a common $p$ and, for each such scalar separately, a segment in $u$ whose endpoints bracket a level strictly there. By continuity a single small closed $r$-cube $P$ with nonempty interior around that $p$ works for all these brackets. Different scalars may use different segments.

Treat a cell read as consecutive scalar reads in a predetermined order inside the cell. The later cell choice remains the original one. Begin on $(P,\partial P)$ with its nonzero class of degree $r$. After $r-s$ chosen invariant scalars have been fixed, let $Z\subseteq P$ be their common level set and $L=Z\cap\partial P$. Keep a class $\alpha\in H^s(Z,L)$ whose successive connecting images back to $H^r(P,\partial P)$ are nonzero. At the beginning this is the top class itself.

If $s>0$, the reader cannot have stopped. A stop would determine $p$, whereas a point supports no such positive-degree class. The next scalar is determined by the fixed transcript. If it were noninvariant, apply §2 using its bracket over $Z$ and the associated segment in $u$. All earlier choices and observed values stay fixed during that variation. This contradicts the remaining budget. Hence the next scalar is invariant.

For any fixed level of this scalar the remaining $s-1$ reads recover $p$ on that level in $Z$ with one nuisance value fixed. All terminal sets are points, so §1 shows $\alpha$ restricts to zero on every level. Decompose it as in §1. At least one summand still has nonzero composite image all the way back to the top. Retain that level and class, and continue. Every chosen prefix actually occurs, as its nonzero class has nonempty support. The procedure reaches $s=0$ with exactly $r$ measurements. Its final set consists of one point, by exact recovery. That point is interior since the relative degree-zero class is nonzero.

## 4. The chosen plan has full dimension

On $P$ the list of $r$ selected scalar functions, with choices now fixed, cannot factor continuously through $t<r$ real coordinates. Suppose it did, via $T:P\to\mathbb R^t$ and a continuous map on its image. Use the same scalar functions on that image and all the same slab partitions and cut levels, now starting at the pair $(T(P),T(\partial P))$. For each prefix pair $(Z,L)$ the target level pair is exactly $(T(Z),T(L))$ because every selected scalar factors through $T$. The map $T$ sends source pairs and both slab subpairs into the corresponding target pairs and slab subpairs. No equality between the boundary and the preimage of its image is required. The terminal point still has empty relative part, since no boundary point has that list of values. Its degree-zero generator pulls back to the original generator. Naturality of the successive connecting maps gives a class pulling back to the nonzero class on $(P,\partial P)$. But the image pair has zero degree-$r$ group by §1. This contradiction proves the claim.

Choose such a transcript independently for each request. All selected scalar functions are invariant on the **same** ball $V$ for each request that selects them. Thus a selected cell $b$ factors locally through the intersection $W_b$ of the answer row spaces using it, as in [Proposition 2](Cells.md). Constancy on the convex fibres gives factorization on $V$, and the resulting functions are continuous because surjective linear projections are open onto their images.

If the rank test failed for some subset of selected cells, the plan of the affected request on its cube at any fixed nuisance value would factor through a basis of the sum of their $W_b$, together with the remaining selected scalar outputs. Their total dimension would be below $r$, contradicting §4. The rank test therefore holds simultaneously. Its linear construction proves the proposition. $\square$

The extra-storage result concerns deterministic sequential choice, with refinements allowed only after actual reads. Proposition 1 of [Cells.md](Cells.md) uses a stronger pointwise certificate model at minimum storage. The two conclusions differ. Here one proves feasibility of a replacement. There one identifies the original read sets.
