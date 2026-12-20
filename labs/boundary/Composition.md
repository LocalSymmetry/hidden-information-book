# What has to survive composition?

[Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#why-do-shortcuts-help) · [Change the order of the blocks](https://localsymmetry.github.io/hidden-information-book/labs/composition.html) · [Reproduce the checks](check_composition.py)

Two networks can implement exactly the same identity function. Their layers can have the same singular values at every depth. On the examples we care about, even their clean hidden states can agree at every layer. Can one still be much harder to correct and easier to disturb?

Yes. The missing measurement is how the **same final question** is read backwards at each intermediate state. The experiment in §4 separates three objects that are easy to conflate. They are the input derivative of the whole function, the response to errors introduced inside the computation, and the response to parameter updates.

## 1. Where depth enters

Write $h_j=F_j(h_{j-1};\theta_j)$ and let $A_j$ be the derivative in the incoming state at one fixed example. Define the suffix derivative

$$
Q_j=A_L A_{L-1}\cdots A_{j+1},\qquad Q_L=I.
$$

If $w$ is the gradient of the final quantity of interest in the last state, its gradient at depth $j$ is $q_j=Q_j^\top w$. An error $e_j$ entering there changes the answer to first order by $q_j^\top e_j$. The gradient in a parameter block is $(\partial_{\theta_j}F_j)^\top q_j$. Even a good incoming gradient is of little use to a branch whose parameter derivatives cannot reach the needed direction.

For a transported infinitesimal change $v_{j+1}=A_{j+1}v_j$ we have the exact pairing

$$
q_j^\top v_j=q_{j+1}^\top v_{j+1}.
$$

If the final answer must move by one unit to first order, the reader at a cut with $\|v_j\|=.001$ must have norm at least a thousand. It can be much larger if it points mostly across the distinction. This is why studying only the size of the forward activations, the size of the gradients, or the two ends of the stack misses part of the story.

Ordinary composition can preserve signals perfectly. Orthogonal matrices do. A fixed shrinkage of $.95$ in the transported direction leaves $.95^{100}\approx.00592$ after a hundred steps. Rotating the direction changes which shrinkage matters next. A bound by the product of operator norms is usually only an upper bound.

## 2. Why residual blocks help and why the shortcut has limits

There are three separate observations.

1. **Representing an update.** In a plain block, preserving the state requires the block to implement the identity on the relevant inputs. In a shape-preserving residual block $h\mapsto h+f(h)$, the zero correction does that. This gives a direct way to extend a shallower computation. The two parameterizations can express the same linear functions and still give very different training trajectories under their usual initializations.
2. **Transporting an update.** With a clean identity path the state derivative is $I+D f$. On a vector $v$ its squared length is $\|v\|^2+2\langle v,Df\,v\rangle+\|Df\,v\|^2$. The signed cross term matters. For $\|Df_j\|\le a_j<1$ the ratio of final to initial length is between $\prod_j(1-a_j)$ and $\prod_j(1+a_j)$. A bounded sum of $a_j$ with a uniform gap from one is sufficient for depth-independent upper and lower bounds. Setting $Df=-I$ erases the state outright. Small constant corrections can also accumulate coherently.
3. **Initializing at scale.** If $B_j$ is a random branch derivative and, conditional on the past and incoming $v$, its action on $v$ has zero mean and second moment at most $c\|v\|^2/L$, then the expected squared length after $L$ residual steps lies between the initial squared length and $e^c$ times it. Expand the square and iterate conditional expectations. This statement is about a mean. It gives no lower singular-value guarantee or statement about a fitted model. For instance a scalar branch equal to $-1$ with probability $1/L$ and $1/(L-1)$ otherwise has zero mean and variance $1/(L-1)$ for $L>1$. Independent copies kill the signal with probability $1-(1-1/L)^L$.

For context see [He et al., §4.1](https://arxiv.org/pdf/1512.03385), who reported healthy gradient norms in their deeper plain network despite the optimization difficulty. [Identity Mappings](https://arxiv.org/abs/1603.05027) investigates direct forward and backward paths. The original ResNet can apply an activation after addition and some shortcuts change dimension. The bare identity calculation applies to an unmodified path. [De and Smith](https://arxiv.org/abs/2002.10444) study initialization scale, [Balduzzi et al.](https://proceedings.mlr.press/v70/balduzzi17b.html) gradient correlations, [Pennington, Schoenholz and Ganguli](https://arxiv.org/abs/1711.04735) dynamical isometry, and [Behrmann et al.](https://proceedings.mlr.press/v97/behrmann19a.html) a sufficient residual invertibility condition.

## 3. A decomposition for a specified task

Use real finite-dimensional spaces with chosen Euclidean coordinates. Fix $r$ independent input changes, stored as columns of $H_0$. Put

$$
H_j=A_jH_{j-1},\qquad Y=H_L,\qquad G_j=H_j^\top H_j.
$$

Assume $Y$ has full column rank, so every $G_j$ is positive definite. In a linear stack the state due to a task vector $a\in\mathbb R^r$ is $H_j a$. In a differentiable nonlinear stack take these as tangent vectors along **one** example. A change discarded completely in this linear model cannot be recovered later without another route. For a network with memory, include every still-accessible memory in the state at the cut.

Add disturbances just after stages $1,\ldots,L$ with one total budget

$$
\sum_{j=1}^L\|e_j\|_2^2/b_j^2\le1,\qquad b_j>0.
$$

The observation is $z=Ya+\sum_jQ_j e_j$. The reader $W$ returns $W^\top z$ and is exact on clean inputs if $W^\top Y=I_r$. Let

$$
C=\sum_j b_j^2 Q_jQ_j^\top,\qquad
D=(Y^\top C^{-1}Y)^{-1},\qquad
W_*=C^{-1}YD.
$$

$C$ is invertible because errors can enter at the output. The sign $\preceq$ below means that the difference is positive semidefinite.

**Theorem 15.9.** The minimum squared error for reading a contrast $c^\top a$, in the worst case over all $a$ and all permitted errors, is $c^\top D c$. One linear reader $W_*$ attains it for every $c$ simultaneously, even allowing nonlinear competitors. Moreover

$$
\boxed{
D=\sum_j b_j^2 G_j^{-1}+\sum_j b_j^2 R_j^\top R_j,\qquad
R_j=Q_j^\top W_*-H_jG_j^{-1}.
}
$$

The first sum measures the separate cost of reading each layer's task vectors. The second measures what is lost by requiring those readings to come from a single terminal reader. It vanishes exactly when each map between consecutive measured layers sends the orthogonal complement of the current task space into the orthogonal complement of the next one.

**Proof.** Let $M$ be the horizontal concatenation of $b_j Q_j$. Its image of a unit ball is the ellipsoid $d^\top C^{-1}d\le1$ because $MM^\top=C$ and $M^\top C^{-1}d$ is the least-norm preimage. For a clean-exact reader, Cauchy–Schwarz gives worst squared contrast error $c^\top W^\top C Wc$ with equality by choosing errors parallel to the pulled-back contrast after scaling. Direct multiplication gives $W_*^\top Y=I$, $W_*^\top C W_*=D$. For any other exact reader $W=W_*+E$ the cross terms vanish since $E^\top Y=0$, so the cost matrix is $D+E^\top C E$.

Even an arbitrary estimator must give one answer at $z=0$. Both $a$ and $-a$ can produce that observation whenever $a^\top D^{-1}a\le1$. The largest possible $|c^\top a|$ there is $\sqrt{c^\top D c}$. One of the two signs must incur at least this much error. This proves minimax optimality. The worst squared Euclidean task error is consequently $\lambda_{\max}(D)$.

For the decomposition, $Q_j H_j=Y$ forces $H_j^\top Q_j^\top W_*=I$. The minimum-norm columns satisfying this constraint are $U_j=H_jG_j^{-1}$. Hence $H_j^\top R_j=0$ and

$$
(Q_j^\top W_*)^\top(Q_j^\top W_*)=G_j^{-1}+R_j^\top R_j.
$$

Weight and sum. Equality with the first sum alone holds if and only if all $R_j=0$. This requires $A_{j+1}^\top U_{j+1}=U_j$ for $1\le j<L$. Conversely these identities let $U_L$ realize the separate minima at every cut. The equality holds automatically when tested on the columns of $H_j$. On the orthogonal complement it holds exactly when $A_{j+1}$ sends that complement into the next complement. $\square$

**Interpretation.** A network may keep each desired change large, yet repeatedly turn unrelated directions into changes that look like the answer. A different reader chosen independently at each layer can miss that failure. A single final reader must be compatible with all those layers.

**A shortcut.** Avoid enumerating paths. Start $C_0=0$ and propagate $C_j=A_j C_{j-1}A_j^\top+b_j^2 I$ alongside $H_j$. Then $C_L=C$. Solve $C_L X=Y$ and invert only the small matrix $Y^\top X$ for the answer. This still requires large matrices for wide networks. Matrix-vector products with $C_L$ can instead use a backward pass through the transposes followed by the forward recurrence with the saved vectors as weighted sources. Approximate solves need residual checks. The result depends on the error metric. A change of coordinates must carry the disturbance ellipsoids with it to preserve the question.

The dependence of roundoff sensitivity on the internal realization of a fixed computation is classical in signal processing. See [Mullis and Roberts](https://doi.org/10.1109/TCS.1976.1084254) for digital filters. The controllability Gramian and minimum-energy inversion are classical, as in [Boyd's notes](https://web.stanford.edu/class/archive/ee/ee263/ee263.1082/lectures/contr2.pdf). The reader is [generalized least squares](https://instruct1.cit.cornell.edu/courses/econ620/Beamer_Lec11.pdf). The taskwise comparison here applies orthogonal projection at every cut. For perturbations at many layers compare [Wei and Ma](https://arxiv.org/abs/1910.04284), whose margin concerns a specified classifier.

## 4. Same blocks, different order

Two coordinates suffice. Write

$$
T_d(x,z)=(x+d z,z),\qquad
d_j=\pm a,\quad a>0,\quad L=2m,\quad \sum_j d_j=0,\quad s_j=\sum_{i\le j} d_i.
$$

Every block is residual. Every block has determinant one and the same singular values. Since $T_d T_b=T_{d+b}$, the entire network and its Jacobian are the identity. The clean inputs $(\pm1,0)$ remain fixed even at intermediate layers. Yet an error in the second coordinate after step $j$ gets multiplied by $-s_j$ in the final first coordinate. The suffix is $T_{-s_j}$.

**A different noise contract.** Now each coordinate at every layer may receive an additive error of absolute size at most $\delta$, independently. We ask when the two final sets of observations for the signs first intersect. Errors in the two runs can differ. This is a collision threshold for any terminal decoder.

**Theorem 15.10.** For a closed sequence of shears, let $t$ be a median of $s_1,\ldots,s_L$. The exact threshold is

$$
\delta_*=\frac{1}{L+\sum_j |s_j-t|}.
$$

For equal step magnitudes and $L=2m$, over all balanced orders,

$$
a m \le \min_t\sum_j |s_j-t| \le a\lceil m^2/2\rceil .
$$

Both endpoints are attained.

**Proof of the threshold.** Read the scalar $x+t z$ at the end. At layer $j$ its coefficients are $(1,t-s_j)$. The largest possible absolute change is $\delta\sum_j(1+|t-s_j|)$. The sum is minimized at a median. Below the threshold the sign is therefore recoverable.

To prove necessity, sort the heights. Give the lower half a sign $u_j=+1$, the upper half $u_j=-1$, splitting ties as needed. Then $\sum u_j=0$ and $-\sum s_j u_j=\sum|s_j-t|$. Starting at $(1,0)$, inject $(-\delta_*,-\delta_*u_j)$ at each stage. The final second coordinate is zero and the first is $1-\delta_*(L+\sum|s_j-t|)=0$. Use the opposite errors on $(-1,0)$. Both runs end at the origin. No final decoder can distinguish them. This proves the threshold directly, including equality. $\square$

**Proof of the order bounds.** Divide by $a$ and view the integer heights as a closed walk. For the lower bound, sum $1=|s_j-s_{j-1}|\le |s_j-t|+|s_{j-1}-t|$ around the walk in these units. Each vertex is counted twice. Equality requires a common point of all traversed unit intervals, equivalently a height range at most two. Alternating signs realize this.

For the upper bound sort the visited heights with multiplicities as $u_1\le\cdots\le u_{2m}$. The sum of distances to a median equals the sum of the top half minus the sum of the bottom half. Expressing each difference by its unit gaps gives

$$
\sum_{i=1}^{2m-1}\min(i,2m-i)(u_{i+1}-u_i).
$$

Every gap is zero or one. Every strictly interior height is visited at least twice on a closed walk, once from each side. Hence the nonzero gaps cannot be consecutive. If a gap occurs at index $m$, the largest possible weight sum is bounded by $m+2[(m-2)+(m-4)+\cdots]$, stopping before nonpositive terms. Without that gap it is bounded by $2[(m-1)+(m-3)+\cdots]$. On either side the closest permitted index to the center has largest weight, and successive indices must be at least two apart. The larger bound is $\lceil m^2/2\rceil$. Going all the way up and then all the way down gives gaps at all odd indices, attaining it. Restore the factor $a$. $\square$

The midpoint construction is a two-dimensional instance of reachability with independent box constraints. See [Girard and Le Guernic](https://skoge.folk.ntnu.no/prost/proceedings/ifac2008/data/papers/0569.pdf) for the general support-function method. Here the median and the extremal orders give a direct calculation from the update list.

## 5. Why the same example also changes optimization

Let every entry of every linear block be an independent trainable parameter with the ordinary Frobenius metric. This includes $A_j=I+W_j$ with all entries of $W_j$ trainable. Fix input $h_0$. To first order, perturbing weights gives

$$
\Delta h_L = \sum_j Q_j (\Delta W_j)h_{j-1}.
$$

If $J$ is the derivative of the output with respect to all parameters, the adjoint of $U\mapsto Q_j U h_{j-1}$ sends $v$ to $(Q_j^\top v)h_{j-1}^\top$. Consequently

$$
K=JJ^\top=\sum_j \|h_{j-1}\|^2 Q_jQ_j^\top .
$$

This is exactly the matrix $C$ in §3 with $b_j=\|h_{j-1}\|$ for nonzero incoming states. It is also the one-example tangent kernel for this parameterization. At a zero of the squared loss $\frac12\|h_L-y\|^2$, the parameter Hessian is $J^\top J$. Its nonzero eigenvalues are those of $K$. Near that solution the output error under a small gradient step is transformed to first order by $I-\eta K$. Large differences between eigenvalues make a single step size inefficient in the local quadratic model. The exact optimum itself has no training error.

For the shears take $h_0=y=(1,0)$, or average the losses for the two signed examples with the corresponding signed targets. They have identical Hessians. In this case

$$
K=\begin{pmatrix}
L+\sum s_j^2&-\sum s_j\\
-\sum s_j&L
\end{pmatrix}.
$$

The best terminal reader in the total-energy model uses the **mean** of the heights, since $D=L+\min_t\sum(t-s_j)^2$ for the scalar task. The independently bounded errors in §4 use the **median**. Mixing those two metrics gives the wrong formula.

**Two exact schedules.** At $L=4k$ take either $k$ repetitions of $(+a,-a,-a,+a)$, or $k$ positive steps, $2k$ negative steps and $k$ positive steps. Both have mean and median height zero. The sums of absolute heights are $2ka$ and $2k^2a$. The sums of squares are $2ka^2$ and $2a^2(k^2+2\sum_{j=1}^{k-1}j^2)$. Hence the ratio of largest to smallest positive Hessian eigenvalue is $1+a^2/2$ in the first case and $1+a^2(2k^2+1)/6$ in the second.

| 64 layers, $a=1/2$ | Frequent reversals | Long runs |
|---|---:|---:|
| End-to-end Jacobian | $I$ | $I$ |
| Clean hidden states on the signed pair | unchanged | unchanged |
| First coordinatewise collision | $1/80$ | $1/320$ |
| Positive Hessian eigenvalues | 64, 72 | 64, 1,432 |
| Condition number on the positive spectrum | 1.125 | 22.375 |

At $\delta=.005$ the first stack still has signed margin at least $.6$. The second allows complete collision. With fixed $a>0$ the threshold falls as $1/L$ in the first family and $1/L^2$ in the second. There is no difference in the clean function or the layerwise singular spectra.

This is a local optimization calculation in a specified parameterization. If only the shear scalars are trainable, every example with $z=0$ has zero derivative with respect to those scalars. Multiple unrelated inputs add cross-example terms to a tangent kernel. Tying weights also introduces cross terms. The experiment says nothing by itself about generalization, speed from random initialization or which parameterization an optimizer will choose. See [Jacot, Gabriel and Hongler](https://arxiv.org/abs/1806.07572) on tangent kernels and [Dinh et al.](https://arxiv.org/abs/1703.04933) on parameterization dependence.

## 6. What does attention add?

A residual path crosses **depth**. An attention edge crosses **positions**. The two operations can cooperate. A receiver can use a copied piece of another token without first replacing its own state. An ordinary local chain must transmit that piece through the intermediate steps. Short paths are a reason for self-attention discussed in [Vaswani et al., §4](https://arxiv.org/pdf/1706.03762).

For one head let $p=\operatorname{softmax}(s)$ and $u=\sum_i p_i v_i$. Its differential is

$$
du=\sum_i p_i\,dv_i+\sum_i p_i(v_i-u)\,ds_i .
$$

The first term moves content. The second changes the choice of source. If the destination depends on the query, this choice can change with the example. A direct edge need not be strong. With one desired score ahead of $N-1$ identical rivals by $g$, its weight is $1/(1+(N-1)e^{-g})$. To get half the mass needs $g=\log(N-1)$ in this example. A value projection or later output projection can still discard the information.

For fixed weights, a positive average bounds the output by the value range, while repeated averaging can erase token differences. Take two scalar tokens and the symmetric mixing matrix with diagonal $1-p$ and off-diagonal $p$. Each step multiplies their difference by $1-2p$. At $p=1/2$ it disappears in one step. At $p=.1$ it falls by a factor $.8$ per step. The residual map $I+P$ on these same scalar values has common-mode gain two, so simply adding a skip does not bound size either. In genuine attention the weights change with inputs. [Dong, Cordonnier and Loukas](https://proceedings.mlr.press/v139/dong21a.html) study rank collapse in a particular pure-attention regime. [Kim, Papamakarios and Mnih](https://arxiv.org/abs/2006.04710) show why a convex average alone does not make dot-product self-attention globally Lipschitz on unbounded inputs.

**A sufficient design rule.** Split a state into a retained variable $x$ and a workspace $z$. An operation $(x,z)\mapsto(x,z+f(x,z))$ preserves the reader of $x$ exactly. Attention can implement a conditional read from $x$ into $z$. Conversely a sequence of writes into $x$ controlled by an unrelated $z$ can produce exactly the shear effect of §4. Even a fixed attention head realizes a shear on the two scalar channels by reading the second value and adding a signed multiple to the first. Which coordinates are useful depends on the question.

More generally write an additive module as $h_i=h_{i-1}+U_i f_i(V_i h_{i-1})$. With $m_i=f_i(V_i h_{i-1})$,

$$
m_i=f_i\!\left(V_i h_0+\sum_{j<i}V_iU_j m_j\right).
$$

A zero product $V_i U_j$ excludes this direct dependence. If all such products vanish, every module can run in parallel on the original input and their writes can be summed. Depth buys a new dependency only when some later read uses an earlier write. A nonzero product alone does not establish that the later function uses it. For attention, include the query, key and value reads and account for any normalization inside the function. See [Elhage et al.](https://transformer-circuits.pub/2021/framework/index.html) on write and read subspaces and kinds of composition. The shear example also warns that parallelizing an exact clean function changes where errors enter.

**Normalization and restoration.** Scaled dot products adjust score size. Layer normalization or RMS normalization controls what a branch sees. In a pre-normalized block $h+f(N(h))$ the derivative includes an unmodified $I$. For $N(h+f(h))$ the normalization derivative acts on the shortcut too. [Xiong et al.](https://proceedings.mlr.press/v119/xiong20b.html) analyze the consequences at initialization. Neither arrangement guarantees stability of every task. A nonlinear restoration can even have zero derivative at both desired signs and still protect their separation. For example $(3x-x^3)/2$ fixes both signs and has derivative zero at each. This helps reject small errors after a discrete decision but obstructs learning through that saturated coordinate. See [the repeated-gate construction](Gates.md).

## 7. How to test the explanation on a decoder

1. Fix a source fact, a protected fact, a dependent output and unrelated prompts. Include a changed operation on held-out cases. Use whole answers as well as a prespecified logit contrast.
2. At each cut include every route that survives it, including accessible cached keys and values. Specify the perturbation metric before measurement. A residual coordinate and a normalized activation can have different scales.
3. Propagate tangent directions for the chosen continuous interventions. Pull back the same terminal contrasts, and compare their extra components with the minimum-norm readers at each cut. A fresh probe trained independently at each layer answers a different question.
4. Measure the key/query contribution and the value contribution separately. Test the predicted high-sensitivity cuts against matched low-sensitivity cuts, directions of equal norm and clean recomputation. Verify finite substitutions separately from infinitesimal derivatives.
5. Reject the proposed explanation on that task if the prospective sensitivity ordering fails, if the protected fact changes, or if an apparent improvement is confined to the two selected tokens while full answers deteriorate. Record compute and the number of sequential stages.

**Scope.** This is a synthesis of reachability, least squares, tangent-kernel geometry and residual routing. The explicit comparison across cuts and the extremal reordering example are derived here. We make no priority claim. The [checks](check_composition.py) cover arbitrary rectangular stacks, controls, exhaustive small schedules, exact collision witnesses and numerical parameter derivatives. They are independent of the [interactive lab](https://localsymmetry.github.io/hidden-information-book/labs/composition.html). No measurement of a trained language model is asserted here.
