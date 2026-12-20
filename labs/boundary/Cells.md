# What can the task tell us about the wiring?

*Hidden Information · Chapter 15 · 20 December 2026*

[Chapter](https://localsymmetry.github.io/hidden-information-book/ch15.html#can-we-find-the-shared-path-without-drawing-it-first) · [Laboratory](https://localsymmetry.github.io/hidden-information-book/labs/cells.html) · [Python checks](check_cells.py) · [Lean counting proof](Star.lean)

A test with two possible endings can reveal more than either ending alone. Suppose the next answer must be $x+v_i$ or $x-v_i$. Before we announce the sign, the data the reader has collected must already determine the pair $(x,v_i)$. The average and half-difference recover it. This observation concerns possible answers. It imposes no addition gate on the machine.

Three questions follow. Which cells must the reader open? What can a shared cell encode? If the answers are only approximate, how much of the conclusion survives?

## 1. A small certificate cannot switch cells

Let the input vary over a connected open set $\Omega\subseteq\mathbb R^{Nd}$. It is stored by a continuous map $E$ in $N$ cells of $d$ real coordinates each. Assume that together the requests distinguish every input and that the information for them comes entirely from this storage. Thus $E$ is injective. By [invariance of domain](https://pi.math.cornell.edu/~hatcher/AT/AT-doublepage.pdf#page=91) it is a homeomorphism onto an open set $U$.

A request needs a linear observation $Mx$ of rank $r=kd$. We can stack all possible answers after a later decision to obtain $M$. For storage $y=E(x)$, a set $B$ of cells **certifies** the request there if every $z\in U$ agreeing with $y$ on $B$ has the same answer. This adapts [Wang and Yin, Definition 1 and Proposition 2](https://arxiv.org/pdf/1404.5743#page=4) to real cells. A deterministic adaptive reader produces a certificate. Holding all its observed values fixed makes it repeat the same decisions. A certificate need not supply a procedure for finding it.

**Proposition 1.** Suppose at every stored point some certificate of at most $k$ cells exists for this request. A unique set of exactly $k$ cells certifies it everywhere. For every correct reader limited to $k$ cells the set of cells read cannot vary with the input, even if a rule for choosing the next cell is discontinuous. Their order may vary.

**Proof.** Fix $y$ and a certificate $B$. In a small open box around $y$ fix the coordinates in $B$. The inverse $E^{-1}$ embeds the remaining $(N-|B|)d$ coordinates continuously into the affine space $x+\ker M$, of dimension $(N-k)d$. The first dimension cannot exceed the second. Indeed, a continuous injection to a smaller Euclidean space, padded by zeros, would contradict invariance of domain. Thus $|B|=k$. At equality the inverse takes the slice onto a relatively open neighborhood of $x$ in the affine space.

If two distinct sets worked at $y$, the two relative neighborhoods would overlap in a neighborhood of $x$. Applying $E$ back gives a relative neighborhood in the first coordinate slice on which the cells of the second are also fixed. A coordinate free in the first and fixed in the second makes this impossible.

For fixed $B$ the set of points certified by $B$ is closed in $U$. For $y_j\to y$ in this set and $z\in U$ agreeing with $y$ on $B$, replace the $B$ cells of $z$ by those of $y_j$. The new points are eventually in $U$ and tend to $z$. Pass to the limit using continuity of $ME^{-1}$. Finitely many disjoint closed sets cover connected $U$. Only one is nonempty. $\square$

**Why continuity matters.** On three independent bits store the first bit and swap the other two exactly when the first is one. A request for the first two input bits always takes two reads but which pair suffices depends on the first bit. The image is discrete.

**Why the probe model matters.** A reader that examines every key before choosing two values is already using information. A probe is a read of an actual stored cell. Arbitrary new adaptive continuous measurements can behave very differently in approximation, as in [Krieg, Novak and Ullrich, Theorem 1](https://arxiv.org/pdf/2412.06468#page=2).

## 2. From two reads to a star

Suppose every request has its own **fixed** read set of exactly the required dimension. Extra stored cells are now allowed. Work on a convex open input domain. For any request choose linear coordinates $(p,u)$ on the input, $p$ giving its independent answer coordinates and $u$ the remaining directions. If the read values determine $p$, they are functions of $p$ alone.

To see this, fix $u$ and vary $p$ locally. The observed cells are a continuous injection of an open set into the same dimension, hence have open image. Moving $u$ slightly while holding $p$ fixed keeps the code in that image. Decoding its original $p$ forces it to be the very same code. Connectedness of each fibre finishes the proof. This is the saturation argument in [Overlap §1](Overlap.md). It needs no continuity of the decoder. For a closed product of balls the dependence conclusion extends by continuity from the interior.

Apply this to the signed task on independent $x,v_1,\ldots,v_n$, with $n\ge2$. Each request sees two cells before its sign arrives. Both cells can depend only on $x,v_i$. A cell shared between $i$ and $j$ thus depends only on $x$. An edge with two shared endpoints would lose $v_i$. This excludes parallel edges as well.

Consequently the graph is a forest of stars, allowing a single edge as a star and ignoring unused cells. Conversely store $x$ at each center and the appropriate packet at each leaf. With $n$ edges and $c$ nonempty components there are exactly $n+c$ used cells. With just $n+1$ cells there is one center. At this minimum the initial joint information has full dimension, so Proposition 1 also covers adaptive choices, including even pointwise certificates, on the open product. This proves **Theorem 15.17**. The standalone Lean file verifies the combinatorial implication starting at the exclusion of two shared ends. It does not verify the topology.

### What is identifiable?

A center $C(x)$ and leaf $L_i(x,v_i)$ need only recover the pair together. For instance $C(x)=x^3$ coordinatewise and $L_i=x+v_i$ work. The addressing is forced even when the values are recoded. The center alone does recover $x$ on the whole space if each pair has a decoder continuous on the entire two-cell space. Indeed its pair map has a continuous left inverse. Its open image is also closed as the fixed set of the pair encoder composed with that left inverse, hence is the entire space. For fixed center value the leaf images as $x$ ranges over its preimages are disjoint nonempty open sets covering $\mathbb R^d$. Connectedness leaves one preimage. The center is then a homeomorphism by invariance of domain.

The domain qualification is real. For $x=(u,t)$ in the open unit disk let $C(x)=(2+u)(\cos 2\pi t,\sin 2\pi t)$ and $L_i=t e_1+v_i/4$, with $v_i$ in that disk. The center can repeat at distinct heights one apart. The corresponding leaf disks are disjoint, so each pair still determines its two inputs. No claim of a uniquely readable center without qualifications is intended.

### One more kind of command

On a full product of independent open block domains, let a finite collection of nonempty subsets $A$ cover $N$ input blocks. Request $A$ must determine those blocks using $|A|$ of the $N$ cells. By Proposition 1 its set $B_A$ is fixed. For cell $b$ define $J_b$ as the intersection of all $A$ that use it. By saturation it depends only on $J_b$. Unused cells are impossible since joint recovery needs all $Nd$ coordinates.

There is a **single permutation** of cells matching $B_A$ to $A$ for every request. To see this, a group of $s$ cells must be allowed at least $s$ inputs in the union of their $J_b$. Otherwise fixing that union would leave more than $(N-s)d$ degrees of freedom to recover through the remaining cells. Hall's marriage theorem matches each cell to an allowed input. In a read set all matches lie in $A$ and cardinality forces equality.

After this relabeling let $P_i$ be the set of requests containing $i$. Cell $i$ can depend on input $j$ only if $P_i\subseteq P_j$. The codes are forced to be individual invertible recodings on their images exactly when the signatures form an antichain with no duplicates. Indeed in the absence of such a containment, each cell can depend only on its matching block and must distinguish its values. Conversely if $i\ne j$ and $P_i\subseteq P_j$, store $x_i+x_j$ at $i$ and leave the other cells unchanged. Every request reading $i$ also has $j$, so the mixing is reversible.

For pair requests on a simple graph without isolated vertices, this means **every vertex must have degree at least two**. A star with $n$ leaves therefore needs exactly $\lceil n/2\rceil$ additional pair requests to force individual recodings. Pair off leaves and, for an odd leftover leaf, join it to an already paired one. An uncovered leaf could still absorb the center. A single additional pair already suffices when $n=2$.

With unrestricted request sizes, the fewest requests for $N\ge2$ distinct individual codes is the smallest $q$ with $\binom{q}{\lfloor q/2\rfloor}\ge N$. This is the classical completely separating systems problem of [Spencer](https://www.sciencedirect.com/science/article/pii/S0021980070800382). For completeness, order the $q$ requests uniformly and take the chain of initial segments. Each signature $P$ occurs with probability $1/\binom q{|P|}$, and at most one can occur. Equal-sized signatures from the middle level attain the resulting bound. The resource price of a large request is its read count.

## 3. A rank test for general observations

Consider finitely many requests $q$ with linear answer spaces $V_q=\operatorname{row} M_q$ in the dual of the input. Now a request can ask for mixtures. Fix the sets $B_q$ of cells it reads. Give cell $b$ width $w_b$ and suppose $\sum_{b\in B_q}w_b=\dim V_q$ for every $q$. Storage may be redundant. Write

$$
W_b=\bigcap_{p:\ b\in B_p} V_p.
$$

**Proposition 2.** On an open convex domain a continuous storage scheme with arbitrary decoders exists exactly when

$$
\dim\left(\sum_{b\in T}W_b\right)\ \ge\ \sum_{b\in T}w_b
\quad\text{for every }q\text{ and }T\subseteq B_q.
$$

Whenever such a scheme exists, linear storage and linear decoders suffice.

**Necessity.** Each cell is constant under motions in the kernel of any observation using it. Thus it is locally constant in the sum of those kernels, the annihilator of $W_b$. One can decompose a small motion into small summands using a linear right inverse to the summation map and stay in the open domain. Convexity extends constancy along the resulting fibre. Freeze all forms in $\sum_{b\in T}W_b$ and vary the independent answer coordinates of request $q$ that remain. Inside a transverse slice the remaining cells of $B_q$ must continuously distinguish all those coordinates. The dimension bound gives the displayed test.

**Sufficiency.** Give each scalar row of a cell its own free linear combination of a basis of $W_b$. For a single request, [Rado's independent transversal theorem](https://page.math.tu-berlin.de/~felsner/Lehre/SemMatS/Literatur/Schrijver-41%3AMatIntersection.pdf#page=3) applied to the repeated basis lists says independent rows exist precisely under the displayed inequalities. Checking whole cells suffices, since using fewer copies of any basis only decreases the requirement. In coordinates of $V_q$ the determinant of the requested rows is therefore a nonzero polynomial. Their finite product remains nonzero, so a single real choice works for all requests. Each requested basis permits linear decoding. $\square$

**A computational shortcut.** The polynomial argument also supplies a test. Sample coefficients independently and uniformly from a finite set of $s$ real numbers, check all requested ranks exactly and keep a successful matrix as a witness. For feasible requests the probability of failure is at most $\min\{1,(\sum_q\dim V_q)/s\}$. This is the [Schwartz–Zippel bound](https://www.fsl.cs.stonybrook.edu/~csasmith/resources/schwartz-zippel-lemma.pdf). To see it, induct on variables and split on whether the leading coefficient in the last variable vanishes. Its degree is at most the total degree minus that last power. Conditional on a nonzero leading coefficient, the univariate root count accounts for the remaining probability. Repeated failures alone never certify impossibility. A deficient subset in the displayed test does.

For example, two real scalars stored in two cells cannot serve $a$, $b$ and $a+b$ with one read apiece. Two distinct requested lines must share a cell, and their intersection is zero. A third cell holding the sum works. More subtly, the three planes spanned by $(x,z)$, $(y,z)$ and $(x+y,z)$ in the dual of three scalars have the same dimensions of all nonempty sums as the three coordinate planes. They share a line. Three distinct read pairs on three cells would each have to use two copies of that line, violating the test. The intersection spaces carry essential information.

At minimum total width with joint observations spanning the full dual, Proposition 1 reduces adaptive probes to the fixed test for equal cells. The same proof works with unequal cell widths when the budget counts scalar coordinates. In the scalar case, free choice of read sets amounts to simultaneous coordinate subspaces in one basis. See [Klyachko on distributive subspace lattices](https://pzhou.org/_media/blog/alexander_a_klyachko.pdf) and the related linear network coding problem of [Grinboim, Shrem and Amrani](https://arxiv.org/pdf/2205.13431#page=5).

**Extra storage and smooth encoders.** There is a useful feasibility statement even with extra cells. For continuously differentiable storage choose one point where every possible subset of cells has locally constant differential rank. Such points form an open dense set, since in any open region a maximal nonzero minor persists near a point of maximal rank, with rank zero immediate. Intersect these finitely many open dense sets. For the actual set chosen at that point for a request, its level surface lies in the target fibre by certification. By the constant rank theorem the kernel of its derivative lies in $\ker M_q$. At the exact budget its row space is $V_q$. Thus the one storage derivative, used as a linear encoder with these fixed sets, suffices for all requests. This proves existence of a fixed linear replacement. It does not say the original reader always uses the same set with spare cells. The [continuous proof for redundant storage](Adaptive.md) uses relative Čech cohomology to obtain the same replacement conclusion without the differentiability assumption.

## 4. What survives an error tolerance?

Now work on closed unit balls, one per block. Use the maximum over the given block norms on products. Read **fixed pairs** before learning the sign. Each signed answer has uniform error at most $\varepsilon$. Averaging and taking half-differences gives separate estimates of $x$ and $v_i$, each with error at most $\varepsilon$. Our statements here do not presume a theorem about approximate adaptive probes.

**Theorem 15.18, graph part.** If $\varepsilon<1$, any $s$ requests must use at least $s+1$ cells in their union. Otherwise fix all other packets at zero and apply the [Borsuk–Ulam theorem](https://www.ias.edu/sites/default/files/Imre%20Leader%20Lecture%20Notes.pdf#page=7) to the union of the read cells on the boundary of the product of $s+1$ unit balls. This boundary is antipodally homeomorphic by radial scaling to the sphere of dimension $(s+1)d-1$. The continuous observation has at most $sd$ coordinates. Equal readings at opposite points give the same estimates of every block, a contradiction since one block has norm one.

The union condition excludes all cycles, including a repeated edge. Conversely orient every component of a forest away from a root. Store $x$ at the root and $z_{\rm child}=z_{\rm parent}+\delta v_i$ on edge $i$. The difference divided by $\delta$ is $v_i$ and the parent's displacement from $x$ is at most its depth times $\delta$. Every positive tolerance is feasible by choosing $\delta$ small enough. With $n+1$ cells the forest is a tree. Section 2 shows exactly which of these trees reach zero error.

**The gain bound.** Let $K$ bound the encoder's Lipschitz constant and $L$ bound each signed decoder's on its attainable pairs. Suppose an edge $i$ has two shared endpoints. Let $X,Y$ have all blocks zero except $v_i=u$ and $v_i=-u$ respectively for a unit vector $u$. For one endpoint choose another edge $j$ using it. Join $X$ to $Y$ linearly as the parameter $t$ runs from $-1$ to $1$, and replace the two zero blocks $(x,v_j)$ by $p$ with $\|p\|\le1$.

Map the boundary of $[-1,1]\times B^{2d}$ to the two cells of $j$, where $B^{2d}$ is the product unit ball. This boundary is an antipodal $2d$-sphere. Two opposite points $(t,p),(-t,-p)$ have equal readings by Borsuk–Ulam. Estimating $p$ from those readings shows $\|p\|\le\varepsilon$. For $\varepsilon<1$ the points therefore lie on the end caps $|t|=1$. Removing the perturbations $p,-p$ moves each code by at most $K\varepsilon$. The common endpoint at $X,Y$ differs by at most $2K\varepsilon$. Repeat for the other endpoint, using its own neighbor. The maximum norm preserves this bound on the pair. At one fixed sign the two targets of $i$ differ by two. Thus

$$
2-2\varepsilon\le 2LK\varepsilon .
$$

For $\varepsilon\ge1$ the claimed bound is automatic. This proves the quantitative part. $\square$

**Near equality.** On the three-edge path store $(a,x+\delta b,x-\delta b,c)$. The two end readers use the adjacent estimate of $x$. The middle reader uses the mean plus or minus the difference divided by $2\delta$. For $0<\delta\le1/2$ the uniform error is $\delta$, $K=1+\delta$ and $L=1/\delta$. Thus $(1+KL)\varepsilon=1+2\delta\to1$. This is sharp in leading order. The finite-gain optimum remains open here.

If each read can also be perturbed independently by at most $\eta$, the **specific displayed decoders** have sharp worst-case errors $\delta+2\eta$ at the ends and $\eta/\delta$ in the middle. The end errors can align. The two coefficients of the middle signed answer have absolute values summing to $1/\delta$, and opposite disturbances attain that gain. Equal disturbances on the two middle cells cancel in the difference and move the mean by at most $\eta$. The [laboratory](https://localsymmetry.github.io/hidden-information-book/labs/cells.html) uses separate perturbations. These are sensitivities of constructions, not a minimax theorem over noisy protocols.

### The cost of writing

Return to the exact $n+1$-cell star. There is a second way to stop mixing. Suppose changing the old value alone is allowed to change at most one cell, for every pair of input settings that differ only there. The center $C(x)$ is locally injective. Indeed $(x,v_i)\mapsto(x,L_i(x,v_i))$ is a continuous injection and is open. Hence for all $x'$ near $x$ some leaf value can be held in common, and equal centers there would contradict joint recovery. More precisely take a product box in this open image, so the same leaf value works throughout a neighborhood. Every sufficiently small nonzero change to $x$ changes the center. By the write budget all leaves are locally constant in $x$, hence independent of $x$. Now all cells are individual invertible recodings on their images. This conclusion holds on open products of balls or the full space.

## 5. Why one extra command identifies a repeated operation

Call the initial encoder $E$, the state update $F_a$ and the final reader $D$. Each maps $\mathbb R^d$ continuously to $\mathbb R^d$. Neither the decoder nor the transition receives a separate clock, previous values or the run length. A word $w$ means apply its updates in order. The desired total increment is $v(w)=\sum_{a\text{ in }w}v(a)$ counting occurrences. For one fixed prefix $w$ assume

$$
\|D(F_w(E(x)))-x-v(w)\|\le\varepsilon_0,\qquad
\|D(F_a(F_w(E(x))))-x-v(w)-v(a)\|\le\varepsilon_1
$$

for every $x\in\mathbb R^d$ and every allowed next command $a$. All bounds here are uniform over the full space.

**An onto lemma.** If continuous $f,g:\mathbb R^d\to\mathbb R^d$ satisfy $\|g(f(x))-x\|\le e<\infty$ for all $x$, then $f$ is onto. At zero error this follows from openness and closedness as in §2. For positive error, $f$ is proper since $g$ is bounded on compact sets. Fix $y$. Take $R>2e$ so large that $f$ of the radius-$R$ sphere misses a ball containing $y$ and $f(0)$. Use the unit sphere of the chosen norm. If $y$ were missed everywhere, the normalized map $u\mapsto f(Ru)-y$ on the sphere would extend across its ball. Move $y$ to $f(0)$ on a straight segment. Next use

$$
u\longmapsto f(Ru)-f(-tRu),\quad 0\le t\le1 .
$$

None of these differences vanish, since any two equal codes come from points at distance at most $2e$. Normalizing gives a homotopy to an odd sphere map. An extension transfers along the homotopy by using a radial collar. But if an odd boundary map extended across the ball, use that extension on the upper hemisphere and its antipodal reflection on the lower to get an odd map $S^d\to S^{d-1}$. This contradicts Borsuk–Ulam. Hence $y$ is attained.

**Theorem 15.19.** Apply the lemma with $f=F_w\circ E$ and $g=D-v(w)$. For every $s$ there exists an $x$ with $f(x)=s$. Subtract the two predictions at that same $x$ to obtain

$$
\|D(F_a(s))-D(s)-v(a)\|\le\varepsilon_0+\varepsilon_1.
$$

At zero error $g=f^{-1}$ and $D$ is a homeomorphism. Thus in the reader's coordinates every operation is translation by its intended increment. Applying this along the prefix gives $D\circ E=I$. The physical hidden coordinates remain free. At nonzero error we assert a bound on the observable update. Neither injectivity nor a metric bound on the hidden representation follows from this argument.

For a common tolerance $\varepsilon$ and prefix length $m$, set $E=I$, $F_a(s)=s+v(a)+2\varepsilon u$ and $D(s)=s-(2m+1)\varepsilon u$, with $u$ a unit vector. The two errors are opposite and the step bound is attained. After $k\ge1$ commands beyond the prefix, use the tested bound for the first extension and sum only $k-1$ step errors. The sharp error bound is $(2k-1)\varepsilon$, attained by the same example. With only length $m$ tested, any constant drift $b$ can hide in $F_a(s)=s+v(a)+b$, $D(s)=s-mb$.

### What can one length still identify?

For exact answers on **all** words of a single length $m\ge2$ there is a simple classification. Put $\tau_t(s)=s+t$. Choose a baseline command $o$, let $v_0=v(o)$, and let $H$ be the closed additive subgroup generated by all $v(a)-v_0$. In coordinates given by the initial encoder, **all solutions** are

$$
E^{-1}F_a E=h\circ\tau_{v(a)-v_0},\qquad
D E=\tau_{mv_0}\circ h^{-m},
$$

where $h$ is any homeomorphism commuting with translations by $H$.

**Proof.** The baseline word gives a continuous left inverse for $E$, so $E$ is a homeomorphism. Write $h=E^{-1}F_o E$, $d_0=D E$. Then $d_0h^m=\tau_{mv_0}$, which similarly gives a continuous left inverse for $h$ and makes $h,d_0$ homeomorphisms. Replace only the first letter by $a$ and cancel the common trailing maps. This gives $E^{-1}F_a E=h\tau_{v(a)-v_0}$. Replacing only the second letter gives commutation with $h$. Commutation extends to $H$ by continuity. Conversely moving the translations through the $m$ copies of $h$ proves the formula sufficient.

If $H=\mathbb R^d$ then $h(s)=h(0)+s$, leaving only constant drift in those coordinates. If $H$ is proper, choose $\|u\|=1$ and $0<\kappa<1$. The map $h(s)=s+\kappa\operatorname{dist}(s,H)u$ is a homeomorphism by the contraction principle, commutes with $H$ and fixes $H$ pointwise while moving other points. The baseline operation has fixed points but is not the identity, so it cannot be conjugate to any translation. One extra tested step removes this ambiguity for any command family.

### Joining the two results

Let a step prepare $n+1$ cells continuously from the live state and fresh packets **before** seeing the address. The only data passed to the rest of the step are two reads made before the sign, with the remaining control information. The result is the next state. Assume the hypotheses of Theorem 15.19 with zero error and commands $(V,i,\sigma)$ requiring increments $\sigma v_i$. In the coordinates $x=D(s)$, precompose preparation with $D^{-1}$ and postcompose the next state with $D$. We now have exactly Theorem 15.17, with no additive split in the implementation. The common cell and addressed reads are forced at this interface. For nonzero error we may still apply Theorem 15.18 to fixed reads on a restricted product of balls using the continuous parametrization $s=f(x-v(w))$ and keeping track of the resulting Lipschitz constants and prefix error. In this last parametrization the direct extended-word bound is $\varepsilon_1$.

## 6. Attribution and limits

Future answers as states have a long history. See [Ehrig and Kühnel, Theorem 1](https://www.numdam.org/article/ITA_1974__8_3_73_0.pdf#page=5), [Jordan, Propositions 4.5 and 4.8](https://gwern.net/doc/economics/mechanism-design/1982-jordan.pdf#page=8) for identification at a dimension bound in another setting, and [Jenkinson Alvarez, Lemma 11](https://arxiv.org/pdf/2610.13881#page=13) for continuous memory lower bounds in sequence models. [Abe, Maehara and Sato](https://arxiv.org/pdf/2102.12232#page=7) explicitly parameterize group operations by invertible changes of coordinates. Here the question is what observed task constraints imply about an otherwise unspecified implementation.

The topological tools, certificate definition, independent transversal theorem, completely separating systems and common-basis problem have prior sources. Our focus is the combination of equality in the read and storage budgets, the graph classification and its error bounds, and the test with two stopping times. We make no claim of historical priority. None of these experiments measures a trained Transformer. A neural attention head with unrestricted access to all keys, a side channel, discrete inputs or a larger live state needs a separate analysis.
