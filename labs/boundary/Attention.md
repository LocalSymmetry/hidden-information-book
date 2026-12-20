# What must a softmax segment send to its neighbor?

One attention head, a fixed query, and the positions it can see. Each position has a finite real score $s_i$ and a value vector $v_i$ in a nonzero Euclidean space with $\|v_i\|\le1$. A segment $A$ sends

$$
Z_A=\sum_{i\in A} e^{s_i},\qquad N_A=\sum_{i\in A} e^{s_i}v_i,\qquad u_A=N_A/Z_A .
$$

Assume nonempty segments. In a numerical implementation send $u_A$ and $\log Z_A$. Two segments combine by adding $N$ and $Z$ separately and normalizing once. The sum is associative. This is the familiar [recursive attention merge](https://docs.flashinfer.ai/tutorials/recursive_attention.html).

## Context determines what counts as an equivalent segment

Allow an appended segment of arbitrary positive total mass $c$ and any value $w$ of norm at most one. This is one legal score $\log c$ and one value in the mathematical model. The new answer is

$$
y(c,w)=\frac{N+cw}{Z+c}.
$$

**Necessity.** Equality of $(N,Z)$ suffices for interchange in all such contexts. It is necessary even if we only check two contexts with the same $c$ and different $w$. Their answer difference is $c(w_1-w_2)/(Z+c)$, which determines $Z$ uniquely. One answer then determines $N$. Thus every sufficient code determines this pair, although it can store the information in other coordinates. This is a statement about distinctions, not a lower bound on the number of reals in an unrestricted encoding.

Example. One segment consists of a single zero value with score zero. Another has four such positions. Both report zero. Append a position of weight two and value one. They give $2/3$ and $1/3$ respectively. The scale discarded by normalization becomes observable at the next join.

**Exact contextual distance.** Compare $(Z,u)$ with $(Z',u')$. Write $p=Z/(Z+c)$ and $p'=Z'/(Z'+c)$. The largest possible output difference for this $c$ is

$$
\|pu-p'u'\|+|p-p'|.
$$

Indeed, align $(p'-p)w$ with the first term. Taking the supremum over $c>0$ gives a one-variable formula. If $u=u'$, it simplifies to

$$
(1+\|u\|)\frac{|\sqrt Z-\sqrt {Z'}|}{\sqrt Z+\sqrt{Z'}}
=(1+\|u\|)\tanh\left(\frac{|\log Z-\log Z'|}{4}\right).
$$

Differentiate $|p-p'|$ to get the maximizing mass $c=\sqrt{ZZ'}$ when $Z\ne Z'$. It is enough to try two opposite unit values along $u$ when nonzero, or any opposite pair when zero. Blindly using an extremely large or small context can miss a large discrepancy.

## A sharp bound under several simultaneous replacements

Let $u_j,u'_j$ denote old and new segment answers, each of norm at most one with $\|u_j-u'_j\|\le\epsilon\le2$. Let

$$
d_j=\log Z'_j-\log Z_j,\qquad
D=\max_j d_j-\min_j d_j .
$$

Include every untouched segment with $d_j=0$. The merged outputs obey

$$
\boxed{\|y-y'\|\le\epsilon+(2-\epsilon)\tanh(D/4).}
$$

This bound is sharp even for two scalar segments. The cost depends on the spread of drift. A common shift across all the available scores changes nothing.

**Proof.** Let $p,p'$ be the two normalized vectors of segment masses. Match $\min(p_j,p'_j)$ within each segment. This matched mass costs at most $\epsilon$ per unit. Unmatched mass costs at most two per unit. The unmatched fraction is $t=\tfrac12\sum_j|p_j-p'_j|$. Therefore $\|y-y'\|\le(1-t)\epsilon+2t$.

The inequality $t\le\tanh(D/4)$ is the sharp Hilbert-distance bound of [Cohen and Fausti, Section 5 and Remark 15](https://arxiv.org/pdf/2309.02413). Here is the two-event proof in this setting. Group the indices on which the new probability exceeds the old. Their initial and final total masses differ by $t$. The relative change of group odds is at most $e^D$, by bounding each group's average mass multiplier by the extrema. If the original odds are $r$, the largest difference is at most $e^D r/(1+e^D r)-r/(1+r)$. Its maximum over $r>0$ occurs at $r=e^{-D/2}$ and is $\tanh(D/4)$. Equal distributions are immediate.

To attain equality take old mass proportions $(1,e^{D/2})$, new proportions $(e^{D/2},1)$, old answers $(1-\epsilon,-1)$ and new answers $(1,-1+\epsilon)$. This spends exactly the allowed error on the matched mass and two on the rest.

**What happens if the query changes?** For a segment with keys of norm at most $B$ and scores $\langle q,k_i\rangle$ with scaling absorbed into the key, put $h=B\|q-q'\|$. Every score changes by at most $h$, so its log mass changes by at most $h$. Applying the bound to singleton positions shows its answer moves by at most $2\tanh(h/2)$ if the values stay fixed. If there is also an approximation, use the triangle inequality and propagate a separate query bound. A mask change, a new downstream query or a residual computation needs its own analysis.

## One more distinction for decoder experiments

This head-level calculation holds the allowed inputs to the merge fixed. A decoder may never generate the two contrasting contexts used in the proof. Conversely, a stored conclusion farther downstream can remain stale even when an earlier head is perfectly recomputed. The [two-box test](https://localsymmetry.github.io/hidden-information-book/labs/two-boxes.html) measured a discrepancy of that kind at the output. It does not identify which of the mechanisms caused it.

[Width under repeated writes](Writes.md) · [Numerical checks](check_writes.py) · [Research programme](README.md)
