# Three channels, four channels or five?

*An arithmetic structure theorem for a final additive layer with a shared input. Proof draft and finite example.*

Suppose each branch sees a common setting $z$ and a private variable $x_i$. We have a full finite grid with a baseline labelled zero for each variable. A branch can produce any vector-valued function of its allowed inputs. Its output reaches the observer only through a fixed matrix with $w_i$ columns. We ask for the smallest total number of columns in

$$F(z,x_1,\ldots,x_t)=b+\sum_{i=1}^t W_i h_i(z,x_i).$$

All programs below have at least one branch. A constant bias is free. The alphabet is part of the problem. Exact integer channels require integer $b,W_i,h_i$, with no overflow, scaling, or nonlinear decoder after the sum. Approximation means arbitrary accuracy on the finite grid by real factors with no size bound on their entries.

## The classification

Let $f_0(z)=F(z,0,\ldots,0)$ and define $A_i(z,x_i)$ by varying only $x_i$ and subtracting $f_0(z)$. First check $F=f_0+\sum_i A_i$ on every cell. If this fails, no width fits exactly or arbitrarily closely, since these are closed linear identities. Given the structural promise the star of $|Z|(1+\sum_i(|X_i|-1))$ probes suffices to determine the widths. Without the promise, the other cells remain tests.

Write $U_i$ for the span of the private contrast vectors, $U=\sum_iU_i$, $r_i=\dim U_i$, $s=\sum_i r_i$ and $a=\dim U$. Let $C$ collect the shared contrasts $f_0(z)-f_0(0)$ as columns and $d=\dim(U+\operatorname{im}C)$.

For integer data take rational spans, set $L_i=U_i\cap\mathbb Z^m$, $L=\sum_i L_i$, and form
$$D=(L+\operatorname{im}_{\mathbb Z}C)/L\cong\mathbb Z^{d-a}\oplus\bigoplus_{j=1}^{h}\mathbb Z/t_j,\qquad 1<t_1\mid\cdots\mid t_h.$$

| Allowed implementation | Minimum total width |
|---|---:|
| Arbitrarily close real approximation | $\max(s,d)$ |
| Exact real realization | $s+d-a$ |
| Exact integer realization of $qF$, integer $q\ge1$ | $s+d-a+\#\{j:t_j\nmid q\}$ |

In each row, given capacities suffice exactly when the sum reaches the listed value and $w_i\ge r_i$ for every branch.

**Proof for exact reals.** Private contrasts force $U_i\subseteq\operatorname{im} W_i$. Spare directions, at most $\sum_i(w_i-r_i)$ of them, must supply the $d-a$ missing dimensions modulo $U$. Conversely choose bases of $U_i$, distribute a complement of $U$ in the full contrast space among spare columns, and split each shared vector in this combined basis or spanning list. No separate restrictions on the finite functions $h_i$ are imposed.

**Proof for integers.** Enlarge each actual branch lattice to $M_i=\operatorname{span}_{\mathbb Q}(W_i)\cap\mathbb Z^m$. This contains $L_i$, which is saturated in it. Thus $M_i/L_i$ is free of rank at most $w_i-r_i$. The sum map sends their direct sum into $\mathbb Z^m/L$, with image containing $qD$. A subgroup of a $k$-generated abelian group needs at most $k$ generators, by lifting to $\mathbb Z^k$. Multiplication by $q$ leaves the free rank unchanged and maps the cyclic summands to cyclic groups of orders $t_j/\gcd(t_j,q)$. They still form a divisibility chain. The minimum generator count is the free rank plus the number of surviving cyclic factors, as seen by reducing modulo a prime dividing the first surviving factor. Conversely take integer bases of $L_i$ and distribute lifts of a minimal generating set of $qD$ among spare channels. All private and shared contrasts then split integrally. This proves the formula. Use Smith reduction for the inclusion of $L$ in $L+\operatorname{im}_{\mathbb Z}C$.

**Proof for arbitrary real accuracy.** The rank bounds $w_i\ge r_i$ and $\sum_iw_i\ge d$ are closed conditions on the private and total contrast matrices. Suppose they hold. Form the concatenated real readout $A$ with bases of $U_i$ and zero padding. Its kernel has dimension $\sum_i w_i-a\ge d-a$. Choose a map $B$ vanishing on $(\ker A)^\perp$ and mapping $\ker A$ onto a complement of $U$ in the full contrast space. Then $A+\epsilon B$ spans that full space for every positive $\epsilon$. Use it to represent the shared contrasts exactly. Keep the old private coefficient vectors, which are supported in their respective branches. Their errors are $O(\epsilon)$ on the finite grid. This construction can require coefficients of order $1/\epsilon$.

## One table separates all three answers

Take shared bits $z,u$, private bits $x,y,w$, and unit vectors $e_1,e_2,e_3$. Use

$$F=e_1xz+(e_1+4e_2)yz+e_1wz+2e_2z+e_3u.$$

Here $s=3,a=2,d=3$. The saturated private lines sum to $\mathbb Ze_1+4\mathbb Ze_2$, while the shared directions add $2e_2,e_3$. Thus $D\cong\mathbb Z\oplus\mathbb Z/2$. The three widths at $q=1$ are **3, 4 and 5**. Doubling the target restores width four over the integers. Testing only field ranks misses divisibility.

Use three columns $e_1,e_1+4e_2,e_1+\epsilon e_3$ and coefficients $xz-z/2-u/\epsilon,\ yz+z/2,\ wz+u/\epsilon$. The error is exactly $\epsilon e_3wz$. [boundary.py](boundary.py) checks all 32 cells at three rational scales.

**Instability is necessary.** For a three-column implementation of maximum Euclidean error $\eta<1/2$, each private variable forces a separate nonzero branch. The line of each branch comes within $2\eta$ of a private difference in the $e_1,e_2$ plane of length at least one. Each unit line direction therefore has absolute $e_3$ component at most $2\eta$. For the shared $u$ flip let $v_i$ be the actual change contributed by branch $i$. Taking the $e_3$ coordinate gives

$$
\sum_i\|v_i\|\ge\frac{1-2\eta}{2\eta}.
$$

This bound survives arbitrary rescaling of the hidden coordinates. It detects cancellation between branch contributions.

## Prior art and boundary

See [Kuo et al.](https://web.maths.unsw.edu.au/~fkuo/pubs/preprint/ksww09-decomp.pdf) for anchored decompositions, [Stanley](https://arxiv.org/abs/1602.00166) for Smith normal form, and [Le, Riccietti and Gribonval](https://arxiv.org/abs/2112.00386) on fixed-support factorization. The width formulas here are deductions under the stated restrictions, with priority unassessed. They describe the final readout. They do not count the cost of implementing each branch function in a real neural network or predict its training dynamics.
