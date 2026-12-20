# A Lean check of the binary tape bound

Run `lean Role.lean` here with Lean 4.37.1. The file imports only `Std`. It ends by printing the logical dependencies of the principal results. The check completed with exit code 0. The reported dependencies are confined to Lean's standard `propext`, `Classical.choice` and `Quot.sound`. The file introduces no axioms and uses neither `sorry` nor `native_decide`.

For the binary experiment, give each recipient one unit of mass. Write $G=2mg$ for the permitted mass guessed correctly, with $m$ rows per answer. The graph connects opposite-answer rows when one tape is accepted by both. The intended $M$ is its maximum matching size and $C$ counts rows with any acceptable tape.

## Verified in [Role.lean](Role.lean)

* `cover_iff_decoder` proves that a row set covers the graph exactly when a tape-only decoder can answer every successful undeleted event correctly. `color` explicitly scans the given finite row list for a surviving true-answer witness. This works even for tapes with no witnesses.
* `mass_bound` proves by induction that success mass is at most the correctly decoded mass plus mass on removed rows. It works for every finite list of row–tape events on the specified rows and all nonnegative weights, using the same decoder.
* `contested_indices` verifies the pairing count after matching. For $n$ remaining positions per side, put the $a$ live left rows first and the $b$ live right rows last. The common live positions are in bijection with $\mathrm{Fin}(\max(0,a+b-n))$ by the shift $j\mapsto n-b+j$.
* `arithmetic` assumes $m=M+n$, $C=2M+a+b$ and $G\ge m$. Writing $d=\max(0,a+b-n)$ and $t=\min(d,G-m)$, it proves $0\le t\le d$, $m+t\le G$, and $C-d+t=\min(C,G+M)$. The arithmetic is generic over linearly ordered commutative rings with decidable comparison.
* `frontier` turns two explicit hypotheses on a feasible relation of success and guess masses into attainment and optimality of $\min(C,G+M)$. The upper hypothesis bounds every feasible $s$ by $C$ and by actual guess mass plus $M$. The paired-allocation hypothesis supplies a realization of $C-d+t$ with guess mass at most $m+t$ for every $t\in[0,d]$.

## What remains outside Lean

The graph and allocation arguments still have to supply those hypotheses. In particular this file does not derive a minimum cover of size $M$ from a maximum matching, construct the randomized encoder, or prove the mass change bound for moving losing rows. It does not connect row normalization and the optimal observer to the abstract feasible relation. For positive $m$, dividing by $2m$ recovers the stated scale. No empirical claim follows from the formalization.
