# When does a feature carry an answer, and when does it help produce one?

**Gnomon research note · 20 December 2026 · Qwen3-4B**

A card names two drawers. One holds K, the other H. Fix the same 66 numbers in the model for both questions. Now change just one of those numbers, from −2.5 to +2.5. The model starts giving both answers exactly as requested. Where were the letters?

We replayed the prompts and looked up the token IDs. Qwen had first given **␠K** and **␠H**, where ␠ denotes a space. It then gave **K** and **H**. An experiment that counted only the exact next token would have made an answer look newly available. Looking inside the output distribution changed our interpretation.

| What we asked | What we found |
|---|---|
| Can an outside observer read the answer? | On displays containing both alternatives, a linear readout of 66 clean activations scored 175/256 across formats. |
| Does replacing those activations move the answer? | On 2,048 opposite-answer swaps, the donor letter won zero times. A different set of 128 coordinates produced 459 donor wins under the same test. |
| Can the network use an identical recording on different answers? | Under suppression, a single recording selected on earlier data supported 147/512 stringent recoveries, across 23 letters. |
| Which aspect of an answer changes? | In a fresh comparison of two fixed settings of unit 138, 114 predictions became exactly correct. In 104 the previous top token already spelled the requested letter with a leading space. |

**Main result.** For a fixed finite set of interventions and a balanced binary task, two integers determine the entire tradeoff between achievable recovery and how well the answer can be guessed from the intervention. For a graded loss, the corresponding quantity is the cost of a partial matching. The theorem can force information to cross a chosen boundary. It cannot tell us what a natural neuron represents without observations of the unedited network.

A final, independent check made the distinction sharper. With the other 65 sites fixed to each prompt’s original values under suppression, letting one coordinate respond increased exact top tokens from **5 to 401 of 512**. Trimming whitespace reversed the direction, from **459 to 401**. The target led among the 26 letters, with all equivalent spellings merged, on **501 and 502** prompts respectively. Five studies used 2,560 distinct prompts in total.

Read the proofs below, or go directly to *Evidence from one decoder*. The offline companion lets you change the drawer, the scalar and the guessing limit. Results are conditional on the model, prompt, sites, alternative recordings, background and response rule. All experiments use synthetic prompts, no fine-tuning and a single next-token prediction.

## Three questions about one feature

A model might store a letter at a site, use it when choosing a letter, or use the site to keep a different pathway working. The same site can do all three. A useful theorem has to specify which question the experiment can decide.

Fix a feedforward computation, a finite set of sites, and a policy for all remaining operations. A **recording** $h$ lists values to write at those sites, in their own layers. Let $F_b(r,h)$ be the output distribution at receiver prompt $r$ under background $b$. At each named site we overwrite the value, even if an earlier overwrite changed what would otherwise be computed there. Other sites follow their specified policy. The prompt cache and the residual stream stay with the receiver unless included in the stated intervention.

1. **Readable information.** For a natural recording $H$ and target $Y$, test what an observer of $H$ can predict on held-out prompts. The observer may see a stated context such as a candidate pair. This is a property of a distribution and a readout. A weak probe cannot certify absence.
2. **Transport.** Fix the receiver and vary the donor. Score the original model's own top choice against the donor's specified answer. With a fixed mask, a target independent of the recipient and no donor input except the recording, successful transport is also a decoding witness. A shared key or restricted set of donors can turn that into a conditional witness.
3. **Reconstruction.** Fix the task and receiver. How accurately can it be solved if the recording is required to reveal little or nothing about the target? Separately measure whether the circuit does better when its surviving units can recompute than when they are clamped. The first question concerns feasible interventions. The second concerns an actual change of computation.

A claim depends on the representation boundary. In the theorem the receiver may still be informative. A state with no answer information by itself may have content jointly with the receiver, as in a parity code.

### The finite recovery theorem

There are $m$ equally weighted recipients of each of two answers, $m\ge1$. The observer knows the test design and the answer pair. The observer sees the chosen recording, with no access to receiver identity, prompt, or encoder random coins. A nonempty finite menu $H$ of recordings can be reused without capacity limits. On each row $r$ an oracle may choose any distribution over $H$, including recordings that fail. The only message from this choice to the receiver is the selected recording. Let $A_{rh}$ say whether the fixed receiver successfully recovers the row's own answer on that intervention.

Write $S$ for average success and $G$ for the accuracy of the best observer guessing the binary answer from the recording. For the class-conditional recording laws $P_0,P_1$, $G=(1+\mathrm{TV}(P_0,P_1))/2$ by choosing the more likely label at each recording. Thus $G=1/2$ is exactly equality of the laws in this balanced design.

Count the rows with at least one success in $C$. Join two opposite-answer rows when they both succeed with **the same recording**. Let $M$ be the size of a maximum bipartite matching.

**Theorem 1.** For every $1/2\le g\le1$ the exact attainable recovery at guessing cap $g$ is

$$
\boxed{S^*(g)=\max_{G\le g}S=\min\left\{\frac{C}{2m},\,g+\frac{M}{2m}\right\}.}
$$

The least guessing accuracy needed for the full attainable ceiling is $\max\{1/2,(C-M)/(2m)\}$. The entire curve is determined by two integers. A maximum matching, a vertex cover of the same size, and a list of witness recordings form a checkable certificate.

**Upper bound.** Give each row one unit of mass. Delete a minimum vertex cover of the graph. By König's theorem this removes $M$ rows. For completeness, start at the unmatched left vertices of a maximum matching and follow nonmatching edges forward and matching edges backward. No unmatched right vertex is reached, since such a path augments the matching. The unreached left and reached right vertices cover every edge and contain exactly one endpoint per matched edge. The empty graph is allowed.

For each recording, every remaining successful row has the same label, or an edge would remain. A recording-only observer can choose that label whenever it exists. It captures every success outside the cover. Hence $2mS\le2mG+M$. Also $2mS\le C$.

**Attainment.** Give each matched pair a shared successful recording. Among $n=m-M$ remaining rows per side, suppose $a,b$ respectively admit any success. Pair as many of the $a$ as possible with the $n-b$ empty rows on the opposite side, then finish the pairing. Exactly

$$
D=\max(0,a+b-n)=\max(0,C-m-M)
$$

pairs have two remaining nonempty rows. Those pairs have no common success, since any such edge could enlarge the matching. Give each remaining pair a common recording that helps one member if possible, arbitrary if neither. The class distributions are identical. The number of successes is $C-D$.

On the $D$ contested pairs, let the unsuccessful members switch to their own successful recordings with probabilities totaling $t=\min(D,2mg-m)$. Use whole switches and at most one fractional switch. This adds $t$ units of success. Every fixed guesser can gain at most the changed mass $t$, so the best observer scores at most $m+t$ in row units. The achieved success $(C-D+t)/(2m)$ equals the upper bound. This includes $D=0$, empty rows and both endpoints. ∎

**Four-row example.** Two recipients need A and two need B. One A row and one B row accept recording 1. The other A accepts only recording 2 and the other B only recording 3. We have $C=4$ and $M=1$. At chance guessing the best recovery is $3/4$. Giving recording 2 to both remaining rows recovers the A. Letting the last B switch to recording 3 with probability $1/2$ raises recovery to $7/8$ at $g=5/8$. At $g=3/4$ all four can succeed. A **single constant** recording achieves only $2/4$ in this example. Sharing distributions is more flexible than using one constant.

**What the test can force.** If every row can be recovered, full recovery at chance is possible exactly when a perfect matching exists. If every opposite pair is incompatible and all rows are coverable, perfect recovery requires a perfectly revealing message. Between those extremes, a matching counts how much of the job can be done by the receiver in conjunction with a common message. A small ceiling can make the chance constraint cheap simply because there are few successes to preserve. Always report the ceiling.

### A stronger, graded result

Now use any finite real loss $L_{rh}$, including divergence from the receiver's ordinary prediction. Put

$$
b_r=\min_h L_{rh},
\qquad d_{ij}=\min_h\{(L_{ih}-b_i)+(L_{jh}-b_j)\}
$$

for opposite-label rows $i,j$. The excess $d_{ij}$ is the price of requiring the two rows to share a recording. Let $D_j$ be the minimum sum of these prices in a matching of exactly $j$ pairs, with $D_0=0$.

**Theorem 2.** The minimum mean loss at $G\le g$ is

$$
\boxed{L^*(g)=\frac{\sum_r b_r+D(k)}{2m},\qquad k=2m(1-g),}
$$

where $D$ linearly interpolates the $m+1$ integer values. No metric assumptions are needed. Losses can even be negative.

**Proof.** At each recording let $u_h,v_h$ be the sums of row masses from each label. The optimal observer gets $\sum_h\max(u_h,v_h)=2m-\sum_h\min(u_h,v_h)$ units correct. A cap $g$ forces at least $k$ units of paired mass. At each recording pair as much of the opposite row mass as possible. Trim to exactly $k$ in total. The paired mass is a fractional matching with each vertex incident to at most one unit. Each paired unit costs at least its $d_{ij}$ in excess over the individual minima. The unmatched excess is nonnegative.

Conversely, for each edge of such a fractional matching send its mass on both sides to one minimizing shared recording. Send each row's remainder to an individual minimizer. The resulting overlap is at least $k$ and the cost is exactly the sum of individual minima plus the fractional matching cost. Any incidental extra overlap is allowed.

To see the interpolation directly, route an edge's mass from a source through its left and right endpoints to a sink with all capacities one. Add a return arc from sink to source with integer lower and upper bounds $\lfloor k\rfloor,\lceil k\rceil$. At any fractional circulation the undirected graph of nonintegral arcs has no degree-one vertex by conservation. Along a cycle one can perturb in both directions, respecting the orientation signs, until an arc reaches an integer. The original circulation is a convex combination of the two new circulations. Repeating gives a convex combination of integral circulations. Their matching sizes are the two adjacent integers, with average $k$. Their cost cannot beat linear interpolation, and mixing the two optimal matchings attains it. ∎

**Shortcut.** Keep just one minimizing recording for each row and one for each opposite pair. This leaves at most $2m+m^2$ recordings and preserves the entire graded curve. It saves subsequent optimization, not the original measurement of an unknown table. In the Qwen design $m=4$. Five matching costs describe every cap. The kit uses small subset dynamic programming, with independent checks by linear programming on row-by-recording probabilities. For larger tables use minimum-cost flow.

**Stability.** If the loss on row $r$ is perturbed by at most $\epsilon_r$ at every recording, the change in $L^*(g)$ is at most $\sum_r \epsilon_r/(2m)$ simultaneously for all caps. Apply each optimizer to the other loss array. Row-constant shifts attain the bound. For unresolved binary cells, filling all unknowns first as failures and then as successes gives valid lower and upper bounds by monotonicity. Missing recording columns can change the conclusion arbitrarily without assumptions on them.

### When a recording can be both read and used

For any finite donor set $D$, let $T(x,d)$ be the response at receiver $x$ to donor $d$. Fix the observed response in advance, for example a top-token category. The column $Q(d)=T(\cdot,d)$ is a sufficient donor code, and every sufficient code determines $Q$ by evaluating the reader at each $x$.

**Proposition.** A donor code can both generate all responses and be recovered exactly from every single response with the receiver known if and only if the rows of $T$ induce the same partition of donors. In that case each row is an injective recoding of the common quotient.

**Proof.** If the code generates the response and is readable back at a fixed receiver, equality of codes and equality of that row's responses imply each other. Hence all row partitions are identical. Conversely take their common classes as the code. Each row is constant within a class and separates different classes. ∎

More generally, for a given receiver summary $z(x)$, join donors $d,d'$ if some $x,x'$ give equal summaries and equal responses. A donor label is readable on every cell exactly when constant along the graph's components. Necessity follows along edges. For sufficiency output the common label of any donor consistent with the observation. For probability vectors corrupted within TV radius $\epsilon$, replace coincidence by distance at most $2\epsilon$. Triangle inequality and the midpoint show this is exactly ball intersection. This is an observational result. A private code recoverable by a special decoder need not be the answer the model actually gives.

### Why recomputation is a separate axis

Let $h^b(r)$ be the trajectory computed with named sites live under background $b$. Replaying it under that same policy reproduces the live output, by induction over sites. Replaying a clean trajectory under a different background need not. If $P_j$ forces the first $j$ selected layers to the original recording and lets later layers recompute, then for any fixed loss

$$
L(P_s)-L(P_0)=\sum_{j=1}^s \big[L(P_j)-L(P_{j-1})\big].
$$

If the first selected layer is also the first edited point, all its MLP coordinates are computed in parallel from the same input. Then $P_1=P_0$. A positive total gap forces one of the remaining $s-1$ jumps to be at least its average. Keep the half-interval with larger average increase to find such a jump in at most $\lceil\log_2(s-1)\rceil$ extra probes. This argument needs no monotonicity. It identifies a conditional change along one order of interventions. It does not give a unique attribution or prove a direct edge between two selected neurons.

**Counterexample.** Let $x$ be a fair sign available to the reader and $b=1$ an unselected signal, set to zero under suppression. Selected sites at two layers are $(1,2-b)$ in system A and $(x,(2-b)x)$ in system B. Both read $z=x(|h_1|+|h_2|+b-2)$ with logits $(6z,0.1,-6z)$. Clean and live-suppressed runs give $z=x$. Replaying the clean selected sites with $b=0$ gives $z=0$, changing the winner. Deleting the selected sites alone gives $-x$. Silencing all three gives $-2x$. The magnitudes agree under every nonnegative attenuation and every matched clean or suppressed donor replacement. All these observed outputs coincide. Yet the clean recording has zero bits about the sign in A and one bit in B. This is why we measure readout, transplant and recovery separately.

With a single fixed recording, the output of a deterministic reader can vary only through the remaining receiver state. If it correctly produces $q$ different answers, at least $q$ distinguishable states of that remaining input are necessary. This follows by pigeonhole. It is a lower bound on distinguishable states, not a claim of $\log_2 q$ bits of Shannon information without a distribution.

## Evidence from one decoder

We used [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c), BF16 with SDPA, without training. Layers and neuron IDs are zero-based. One neuron means one post-gate coordinate just before an MLP down projection, at the final prompt position. "Suppressed" means that the other MLP coordinates at that position in the stated layers were zeroed. Attention, residual connections, other positions and later layers continued to run. A **pass** requires both the requested symbol as the top choice over the entire vocabulary and KL from the original next-token distribution at most 0.2 nats. Every prompt stays in the denominator. This recovery test differs from certification by the full community test.

### 1. What could we read or move?

The 66 coordinates came from layers 21–28 of community c0, chosen after the [earlier two-prompt case study](https://github.com/LocalSymmetry/hidden-information-book/tree/12b8fae242b26f95a9d2e5a00f23e0434de5a0c2/labs/community). A comparison set of 128 came from a signed transfer score on earlier discovery prompts, across layers 20–33. We froze both. Different sizes, training objectives and layer ranges preclude a method ranking.

The first new sample comprised 64 eight-prompt worlds, each with two target letters, two positions and two choices of distractor. We crossed all eight recipients with all eight recordings within each world. A column is one actual donor. We converted relative XOR offsets back to donor indices before matching. A separate donor from a disjoint letter set had its answer absent from the recipient's two slots. Unedited predictions were correct on all 512 prompts.

| Frozen sites | Linear readout, both candidates present | Opposite-answer swaps yielding the donor | Donor absent from receiver slots |
|---|---:|---:|---:|
| 66 community coordinates | 175 / 256 | 0 / 2,048 | 0 / 512 |
| 128 signed coordinates | 256 / 256 | 459 / 2,048 | 116 / 512 |
| Entire residual entering layer 29 | Not probed | 1,382 / 2,048 | 235 / 512 |
| No write | — | 0 / 2,048 | 0 / 512 |

The probe was a fixed ridge readout, trained on one prompt format and scored on the other, then reversed. Its restricted choice uses the two candidate identities. Even without using the key, a presence detector could score 75% pooled because one distractor condition hides a candidate. The displayed subset keeps both present. On this subset C66 scored 88/128 and 87/128 in the two directions. None of 199 within-world training-label flips equaled the pooled 175. In unrestricted 16-letter classification, C66 got 93/512 and S128 got 506/512. Different prompts within a world are related. The label flips are diagnostics, not population significance tests.

Only 2,046 of the 2,048 opposing C66 edits retained the original winner. The other two produced a third outcome. The residual control also sometimes moved the request. For disjoint donors, the requested donor position applied to the recipient's table won 101 times on Items and 171 on Drawers, compared with 155 and 80 wins for the donor answer. We scored these separately.

### 2. How much answer information is required by the intervention?

Optimize independently per eight-row world, with the two possible answers known in that world. The observer sees the recording but no receiver state. The first three numeric columns count successful recipient rows summed over 64 worlds. A single recording chosen separately for each world by inspecting its full matrix is an oracle baseline. It cannot claim out-of-sample transfer.

| Recording and background | Best single recording per world | Ceiling at chance | Unrestricted ceiling | Minimum mean guessing for ceiling | Extra mean KL at chance |
|---|---:|---:|---:|---:|---:|
| Residual entering layer 29 | 301 | 420 | 512 | 67.97% | 0.5646 |
| C66, intact | 512 | 512 | 512 | 50.00% | <0.0001 |
| S128, intact | 499 | 510 | 512 | 50.39% | 0.0024 |
| C66, clean recordings under suppression | 6 | 6 | 6 | 50.00% | 0.0283 |
| C66, recomputed recordings under suppression | 202 | 208 | 208 | 50.00% | 0.0150 |

Replacing the dense residual has a measurable price. Its 64 maximum matchings total 164 edges, so chance permits $256+164=420$ successes. No one cap was pooled across worlds. For the adapted C66 menu only 208 rows could be recovered at all. **Its chance ceiling is low.** Six worlds had no successful row. Even though all 208 were compatible with chance, grading the entire output distribution gives a small positive cost. Conversely, high S128 decodability does not imply its labels are indispensable. Most original answers can survive an answer-independent selection from this menu.

### 3. What changes when we let the neurons respond?

For C66 on the first 512 inputs, the suppressed network passed on 149 rows when the remaining units computed, zero when they replayed their own original recordings, and five when the entire MLP output was silent in the eight layers. Top-choice counts alone were 274, 12 and 86. The 149-versus-zero gain was 29.1 percentage points with a descriptive paired interval of 25.2 to 32.8 points. The bootstrap resampled pairs of adjacent worlds within format, 20,000 times. Larger eight-world blocks share alphabets and permutations, so the kit also reports block means. No trial supports a population estimate across models.

There were 144 rows on which live computation passed and both controls failed. Zero of those additionally met both 0.7-nat tests for deleting C66 and silencing its entire layer set. The experiment is evidence about a specific perturbation. It does not establish intact-network necessity.

Start with the 66 live, then force successively more layers of them to their clean recipient values, leaving the others responsive. The number of passes went through **149, 149, 144, 159, 204, 186, 223, 229, 0**. Neither monotonicity nor additivity is warranted. The last transition singled out eight neurons in layer 28.

### 4. An independent check with a fixed recording

Before scoring a second set of 512 prompts, we selected the actual suppressed recording nearest the mean in squared Euclidean distance on the first sample. Its source answered D. No new recipient could influence this choice. The second set used different tags and eight additional target letters, Q, R, S, T, U, V, W and Y. The ordinary model again got 512/512.

| Suppressed treatment | Familiar letters / 256 | New letters / 256 | Total / 512 |
|---|---:|---:|---:|
| Silence all MLP coordinates in the interval | 6 | 0 | 6 |
| Fixed clean recording from the same source | 0 | 0 | 0 |
| Permute the fixed adapted values within layers | 6 | 3 | 9 |
| One fixed adapted recording for every prompt | 86 | 61 | 147 |
| One constant mean of adapted recordings | 96 | 78 | 174 |
| Let all 66 compute | 78 | 65 | 143 |
| Let the last eight compute, first 58 replay recipient values | 115 | 108 | 223 |
| Let the last eight compute, first 58 use one clean mean | 105 | 87 | 192 |
| Let the last eight compute with all earlier MLP units silent | 7 | 0 | 7 |

The fixed adapted vector beat silence on 141 rows and lost on none. The paired gain was 27.5 percentage points, with a descriptive 95% interval of 23.8 to 31.3 points resampling worlds within the four format and alphabet cells. A constant recording supported 23 distinct correct symbols and both answers in 28 of 64 worlds. The recording could not vary with the target. Some information used to distinguish those outputs must be available elsewhere. This does not exclude a constant bias for particular letters or a natural code that varies before the intervention. Compared with live computation, the fixed adapted recording won 51 rows and lost 47. Similar totals mask a change in which prompts succeed.

**Where the last layer matters.** Within each of four cells the first eight worlds were used for neuron selection. With the other 65 forced to receiver-clean values, unit 138 passed 137/256 selection prompts and each alternative passed zero. We retained all 256 remaining prompts for an independent comparison.

| Treatment for the other seven layer-28 members | 138 held at receiver-clean | 138 allowed to recompute |
|---|---:|---:|
| Held at receiver-clean | 2 / 256 | 149 / 256 |
| Allowed to recompute | 0 / 256 | 114 / 256 |

In both rows the earlier 58 values are clean recipient recordings, and the MLP units outside the 66 remain silent. Each horizontal comparison changes exactly one coordinate. The first gained 147 and lost zero cases. The second gained 114 and lost zero. Releasing 138 alone preserved 111 of the 114 successes obtained by releasing all eight. This is strong conditional evidence that one value mattered. It remains possible for the other 65 clamped values and all unedited paths to contain answer information.

### 5. Can one constant substitute for the response?

We froze one scalar, +2.5, using the first sample's median response of 2.546875 under suppression. No sweep over the new data chose that value. A third, separate set of 512 prompts introduced Labels and Digits alongside new instances of Items and Drawers. All three 512-row data sets were disjoint. We still judge the very next token. Additional generated text is outside this test.

In the first experiment below, the other 65 coordinates receive their own clean values for that prompt. In the stronger control they receive **one constant vector**, the mean of the original clean recordings in the discovery sample. All other MLP coordinates at the final position of these eight layers are still zero. Within each set of rows only layer 28, coordinate 138 changes.

| Other coordinates | Treatment of unit 138 | Items | Drawers | Labels | Digits | Passes / 512 | Correct top alone |
|---|---|---:|---:|---:|---:|---:|---:|
| Ordinary model | Unedited | 128 | 128 | 0 | 128 | 384 | 384 |
| 65 recipient values | Replay clean | 0 | 1 | 0 | 0 | 1 | 2 |
| 65 recipient values | Recompute | 68 | 80 | 0 | 0 | 148 | 195 |
| 65 recipient values | −2.5 | 18 | 2 | 0 | 0 | 20 | 63 |
| 65 recipient values | 0 | 46 | 59 | 0 | 0 | 105 | 165 |
| 65 recipient values | +2.5 | 74 | 80 | 0 | 0 | 154 | 199 |
| 65 constants | Recompute | 58 | 84 | 0 | 0 | 142 | 184 |
| 65 constants | −2.5 | 7 | 3 | 0 | 0 | 10 | 75 |
| 65 constants | 0 | 37 | 65 | 0 | 0 | 102 | 151 |
| 65 constants | +2.5 | 57 | 83 | 0 | 0 | 140 | 186 |

**The strongest control.** Under the fixed background, +2.5 gained 130 passes over −2.5 and lost none. The gain was 25.4 percentage points across all 512 cases. A descriptive 95% interval from 20,000 paired resamples of eight-row worlds within format was 22.3 to 28.3 points. Against zero the gain was 38 passes with no losses. The smaller effect against zero matters. A negative setting could itself cause damage. At KL cutoffs 0.1, 0.2 and 0.3, the respective counts were 116, 140, 151 for +2.5 and 1, 10, 21 for −2.5. All 140 primary successes had a strict top choice.

The **130 additional passes themselves** covered 16 letters and both answers in 23 eight-prompt worlds. Of those gains, 71 changed a wrong winner into a correct one and 59 improved fidelity on an already correct answer. Counting top choice alone, 111 wrong choices became correct and none went the other way. The old winners in all 111 cases were outside the monitored single-token letters and digits. This prompted one more test.

**One real pair.** Card 9011611 puts K in drawer 1 and H in drawer 2. Only the requested drawer changed. At −2.5 neither answer won. At +2.5 both won with KL 0.154 and 0.018 nats. The two runs used identical values for the entire 66-coordinate intervention at each setting. For the primary successes the unedited inputs to the downstream computation must take at least 16 distinguishable states, since a deterministic reader emitted 16 different correct winners with an identical intervention. This count makes no claim about the number of neurons needed to implement those states.

**Scope of the response.** With the other 65 set to recipient values, +2.5 preserved all 148 successes under recomputation and added six. Among the 256 original-format prompts it beat zero by 49 cases. In the exploratory sweep from −8 to +8 the pass counts were 0, 0, 20, 105, 128, 154, 160, 166, 172 at −8, −5, −2.5, 0, 1, 2.5, 4, 6, 8. The selected dose was neither unique nor optimal on this sample. At all 512 prompts, recomputation under suppression yielded a positive value, whereas the natural value was negative in 505. The respective medians were +2.671875 and −3.890625. Removing 138 alone from otherwise intact Qwen changed **zero** of 512 top choices. So did both ±2.5 settings in the intact network. The large effect depends on the background.

**Where the prediction failed.** The ordinary model chose a token outside the monitored letters and digits for every Labels prompt. That template cannot demonstrate restoration of a normally correct first symbol. The Digits format is decisive. Ordinary Qwen was correct on 128/128, and neither the preselected positive setting nor recomputation with the other 65 clamped clean produced even one correct top choice. The experiment gives no basis for a universal repair rule.

**Numerical correction.** The first cached run on this sample exceeded the prespecified TV tolerance of 0.005 on Digits (0.01264), although its top choices agreed. It aborted before saving outcomes. The replacement used the identical prompts, settings and thresholds with full sequence shapes and no KV cache. For each format's first 32 prompts the ordinary reference and three independent end-to-end +2.5 comparisons had identical winners and maximum TV zero. The single-coordinate results above all use the replacement run.

### 6. What did the scalar recover?

A fourth experiment recorded the actual winning token IDs. It used 512 fresh prompts and an independent replay of the preceding 512, with the same two constant interventions. The replay agreed on every saved category, target margin, target log probability, winner-change flag and KL. It revealed a crucial detail about drawer K and drawer H. The two previous winners had been **a space followed by K** and **a space followed by H**. Both letters were already correct if a leading space was allowed.

Let $A$ be the 26 individual tokens spelled by an unprefixed capital. Use the ten digit tokens for Digits. For a target token $y\in A$ and model distribution $p$, an exact identity gives

$$
\Delta\log p(y)=\Delta\log p(A)+\Delta\log p(y\mid A).
$$

This leads to a precise test of what changed. Write $p_-$ and $p_+$ for the two settings. Construct a distribution with mass $p_+(A)$ and the old conditional probabilities on both $A$ and its complement. Construct another with mass $p_-(A)$, the new conditional law inside $A$ and the old one outside. The first distribution lets the original favorite compete with other token classes on different terms. The second changes the relative scores of the letters. These are controlled calculations on the output distributions. Neither is a claim that an internal neuron implements such a factorization.

On the **256 fresh Items and Drawers** prompts, the exact top count went from 79 to 193. All 114 changes into the correct answer were gains, with zero reverse changes. Of those, 110 had strict target margins at both ends. The other four involve a tie. Of the 114, **all 114** already had the correct letter strictly ahead of every other unprefixed capital. Changing only the mass on the set of capitals gave the target a strict top in 113 of those 114. Changing only their relative probabilities did so in zero.

| Fresh prompts | Exact top at −2.5 → +2.5 | Correct and KL ≤0.2 | Correct leader among plain symbols | Mean gain in log class mass | Mean gain within class |
|---|---:|---:|---:|---:|---:|
| Items, 128 | 33 → 90 | 11 → 57 | 118 → 118 | 1.827 | 0.028 |
| Drawers, 128 | 46 → 103 | 5 → 82 | 124 → 126 | 0.963 | 0.005 |
| Labels, 128 | 0 → 0 | 0 → 0 | 66 → 66 | 2.575 | 0.154 |
| Digits, 128 | 0 → 0 | 0 → 0 | 63 → 64 | 4.100 | −0.130 |

The two primary formats gained 1.411 nats per prompt in mean log target probability. Of this, 1.395 came from class mass and 0.016 from conditional identity. An increase in log mass from a very small base can still leave the target far from winning, as Digits illustrates.

**A scoring problem uncovered after inspection.** The tokenizer has distinct tokens for K with and without a leading space. On the 114 conversions, the old winning token in 104 was already the requested symbol after stripping whitespace. The other ten decoded as Give, Read, Card or File. All 72 converted examples that also passed the KL gate were already right when stripped. On all 256 rows the stripped top count went from 203 to 194, with 10 gains and 19 losses. This last measurement was exploratory. It motivated one final independent test.

### The consequence for the theorem

A success criterion is part of the mathematical object. If success under one criterion implies success under another for each row and recording, their optimal recoveries obey the same order for every guessing cap. Indeed each feasible policy has weakly larger success under the looser rule. The difference between the unrestricted and chance ceilings need not have a fixed direction. With two rows, one of each label, let each accept only its own recording. Their difference is $1/2$. Adding a common acceptable recording makes it zero. Starting instead with two empty rows and adding those two separate successes raises the difference from zero to $1/2$. Changing the scoring rule can change what information looks necessary in either direction.

A deterministic grouping $\pi$ of tokens gives a second useful identity. Sum the probabilities in each group before scoring. For clean distribution $p$ and edited $q$ with full support, the chain rule gives

$$
D(p\Vert q)=D(\pi p\Vert\pi q)
+\sum_z(\pi p)_z\,D\big(p(\cdot\mid z)\Vert q(\cdot\mid z)\big).
$$

Substitute the product of group probability and within-group conditional probability into the logarithm and sum. The second term is nonnegative. A change in spelling alone can create a substantial full-vocabulary KL. Also, trimming the winning token and taking the winning group after summing probabilities are different operations. A class with two tokens of mass 0.30 each beats another with one token of mass 0.40 even though the latter has the individual winner. We therefore measure both.

### 7. Separate the decision from its spelling

We locked a fifth set of 512 fresh Items and Drawers prompts. Half requested letters from the extended alphabet. We decoded every token ID in isolation. Exactly 78 IDs became one of A–Z after removing whitespace. Each of 26 groups contains the spellings of a single capital. The remaining tokens form OTHER. This is an explicit equivalence relation on the first token. A different equivalence relation can be appropriate for generated text, code or other tasks.

Let $B$ be the union of the 26 groups, $B_y$ the group for letter $y$, and $t_y$ the plain token. Then

$$
\log p(t_y)=\underbrace{\log p(B)}_{\text{any letter}}
+\underbrace{\log p(B_y\mid B)}_{\text{which letter}}
+\underbrace{\log p(t_y\mid B_y)}_{\text{which spelling}}.
$$

The identity follows by multiplication. It also gives an exact test for invariance of the decision. Write $z_j$ for the logits and $\ell_y=\log\sum_{j\in B_y}e^{z_j}$ for each merged letter logit. All probabilities conditional on emitting a letter are unchanged under an edit **if and only if** the shift in $\ell_y$ is the same for every letter. Indeed, every conditional log odds is $\ell_y-\ell_{y'}$. Equality of those differences forces a common shift. A common shift cancels on normalization. The range of the shifts is exactly the largest absolute change in any pairwise log odds. This can be sensitive to extremely unlikely letters, so we also measure total variation. A stable winner alone is a weaker observation.

The same argument works at any node of a tree of token groups. This supplies a practical check on a proposed interpretation. Before calling a change in the exact token a change in the decision, test the appropriate groups and show how much variation survives within them.

**Fifth experiment.** On 512 fresh prompts the unedited model got all 512 exact. Below, the first three edited conditions hold the other 65 values at one discovery mean. The last two instead hold them at each recipient’s clean recording. In both backgrounds every MLP coordinate outside the 66 in the interval remains silent at the last position.

| Background and unit 138 | Exact token | Trim winner | Best of 26 letters | Best of 27 groups | Exact + KL | Group + grouped KL |
|---|---:|---:|---:|---:|---:|---:|
| Unedited | 512 | 512 | 512 | 512 | 512 | 512 |
| Fixed 65, −2.5 | 143 | 400 | 480 | 378 | 16 | 282 |
| Fixed 65, zero | 300 | 361 | 486 | 353 | 173 | 264 |
| Fixed 65, +2.5 | 369 | 369 | 488 | 364 | 254 | 280 |
| Recipient 65, replay 138 | 5 | 459 | 501 | 449 | 2 | 388 |
| Recipient 65, recompute 138 | 401 | 401 | 502 | 394 | 293 | 327 |

Both KL columns require a correct winner and KL ≤0.2 at their respective resolution. The 26-way metric ignores OTHER. It asks which letter leads even when the model would emit something else. The 27-way metric requires the correct letter to beat the combined mass of all nonletter tokens. This is stricter in some cases than beating every other individual token. Ties with the target fail both grouped tests.

**Fixed −2.5 to fixed +2.5.** The plain top gained 226 and lost zero. Of those 226 gains, 210 were already correct after trimming, and 222 already led among the 26 merged letters. On the stripped metric the edit won 16 and lost 47. The 26-way leader improved by eight. The 27-group top fell by 14, and the corresponding grouped recovery fell by two. The gain in exact recovery was 238. These comparisons use the same rows.

**Natural replay to recomputation under suppression.** This is the sharpest reversal. The exact top gained 396 and lost zero. Of those gains, 392 were already correct after trimming. On the stripped metric the edit won four and lost 62. In Items the count fell from 242 to 215, and in Drawers from 217 to 186. The 26-way choice had four wins and three losses. The 27-group choice lost a net 55. The experiment failed the prediction of a 15-point stripped improvement on each format. Even though full-vocabulary KL fell from 6.082 to 0.630 nats on average, grouped KL rose from 0.315 to 0.581.

| Mean gain in log probability of the plain target, in nats | Any letter | Which letter | Which spelling | Total |
|---|---:|---:|---:|---:|
| Fixed +2.5 relative to −2.5 | −0.043 | +0.025 | +1.554 | +1.536 |
| Recompute relative to replay | −0.274 | +0.009 | +5.718 | +5.453 |
| Fixed +2.5 relative to zero | +0.048 | +0.007 | +0.296 | +0.351 |

Averages are over all 512 prompts. The full-token improvement came predominantly from which spelling the model favored. This holds even relative to zero, although the effect is much smaller. Relative to zero, +2.5 gained eight stripped answers and two within-letter leaders. The direction depends on the control.

The exact invariance criterion fails. In a diagnostic check, merged logit shifts differed across letters on every prompt at the two fixed settings. The median TV distance between the conditional letter distributions was 0.00021, the mean 0.02175, the 90th percentile 0.06457 and the maximum 0.42644. A few prompts can have meaningful content changes. Describing the site as a pure whitespace neuron would overstate the evidence.

**Transport with spelling accounted for.** On the same fresh prompts we also restored the intact network and transplanted the original groups from opposite-answer donors. The first comparison changes the request while keeping both slots identical. The second uses two different tables and a donor answer absent from the recipient’s choices. The table counts donor wins after trimming.

| Donor and group | A–P | Additional eight letters | Total |
|---|---:|---:|---:|
| Changed request, C66 | 0 / 128 | 0 / 128 | 0 / 256 |
| Changed request, S128 | 49 / 128 | 0 / 128 | 49 / 256 |
| Disjoint slots, C66 | 0 / 256 | 0 / 256 | 0 / 512 |
| Disjoint slots, S128 | 57 / 256 | 0 / 256 | 57 / 512 |

The 256 matched crossings are 128 reciprocal pairs. In the disjoint test, a mere change of requested slot cannot supply the absent donor answer. All 57 stripped donor wins were exact. When aliases were merged before choosing, the donor led among 27 groups in 60 cases, all in the familiar alphabet. The natural baseline never gave that answer. S128 was selected using familiar letters. It provides an example of conditional content transfer in-distribution. Both transfer predictions on the additional letters failed.

### How to use the result

Start with a score that respects the task. A parser requiring an exact next token and a person accepting either spelling have different success relations. Measure both if the interpretation depends on that difference.

For each proposed feature record four quantities together. Measure what can be read from its natural values, what follows it across a controlled transplant, how much information is required by the menu for a stated recovery level, and what changes under recomputation in each background. Repeat these measurements after grouping equivalent outputs. If the conclusions diverge, identify the level at which they diverge before giving the feature a name.

For this model and intervention, the evidence supports **conditional control of how the first token is emitted**. It also shows limited transport of familiar donor letters by a separate set. It leaves open how unedited Qwen retrieves a letter, where the relevant information originates, and whether any conclusion survives another model, later generated tokens or natural text.

## What we checked and what failed

The experiments form a sequence. Only the predictions in each dated working plan were fixed before its own outcomes. They were written locally. The stored hashes allow later integrity checks. They are not independent timestamps or a public preregistration. Each new stage followed discoveries on the earlier rows. These are experiments on one frozen model and synthetic prompts. Prompts within a group share letters, slots and instructions. No count of crossings is a count of independent models.

| Plan | Result | Interpretation |
|---|---|---|
| H1, H3, H4 | Met | Natural accuracy, intact C66 chance gap, and suppressed C66 recomputation exceeded their criteria on each initial format. |
| H2 | Missed | Residual swaps produced the donor answer on 759/1,024 Items and 623/1,024 Drawers, below the requested 80%. |
| H5 | Missed | Adapted C66 reached only 110/256 and 98/256 even unrestricted. The planned ceiling prerequisite was 50% on both. |
| H6 | Missed | Signed transfer exceeded C66 on both, but its extra chance gap appeared on Items only. |
| R1, R2 | Met | C66 exceeded 65% in each planned pair-choice test. S128 exceeded 50% in each 16-way readout. We also restricted to displays containing both candidates. |
| P1, P3, P4 | Met | Fixed recording versus controls, held-out singleton release, and within-layer permutation tests passed. |
| P2 | Missed | Releasing the final eight gave 95 versus 102 successes on Items and 128 versus 41 on Drawers. The five-point benefit did not hold on Items. |
| T1, T2, T4, T5, T6 | Met | The preselected value worked on original formats, beat zero, had a small removal effect intact, supported multiple symbols on a fixed background and showed the predicted sign pattern. |
| T3 | Missed | Transfer to the two new formats failed, including Digits with its perfect native baseline. |
| F1–F4 | Met | Raw top changes, earlier class lead, probability substitutions and average log mass all met the locked criteria. The diagnostic of trimming the winning token came after these outcomes. |
| I1, I2 | Met | Plain top improved. Most gains already had the right trimmed symbol and within-letter leader. These were one-sided limits on improvement and allowed losses. |
| I3, I4 | Missed | In both donor tests S128 transferred some familiar letters. Neither group transferred a single additional letter. |
| I5 | Missed | Recomputing 138 reduced stripped accuracy in both formats. |

### Checks on the argument

We enumerated all 8,256 binary tables of sizes $2\times3$, $4\times3$ and $6\times2$. For each we compared the bound at a grid of guessing limits with exhaustive equal mixtures of two deterministic row policies, including duplicates. All 49,344 comparisons agreed. We also compared graded optimization to a linear program on 192 random signed-loss cases. On the first Qwen data set a direct program in row-by-recording probabilities independently checked 288 binary or graded optima across 12 conditions, two prompt groups and six guessing limits. The worst discrepancy was below $2.5\times10^{-8}$. Every primary table had a matching and a vertex cover of equal size.

Lean 4.37.1 checked the cover-to-decoder equivalence, the bound on weighted events, the pair count and an abstract optimization theorem conditional on feasibility hypotheses. The matching construction, randomized assignment and graded result are proved on paper. The file does not certify model behavior. Six research lanes contributed the response factorization, stability analysis, conditional interventions, selection design, literature comparison and adversarial checks.

### Numerical and statistical boundaries

For experiments 1 and 2 the code reused the receiver's prefix. On the sampled ordinary-model checks, maximum total variation relative to full prompt evaluation was below $2.1\times10^{-7}$ and 0.00168 respectively, with no top disagreements. Those checks do not certify every edited distribution. The later accepted runs used the full prompt. Each trial reports the original full-vocabulary top and KL rule separately from any diagnostic threshold. The optional paired intervals hold the fitted model and formats fixed. They describe within-design variation only. Shared alphabets and deterministic arrangement of slots further limit inference.

Do not infer that a coordinate with no effect in the intact network is globally dispensable, that a recording selected by an oracle is how a natural network operates, or that failure to move a donor letter proves zero information. A scalar that improves exact token fidelity may help to deliver a decision made elsewhere. The controls here cannot identify a unique path or a natural division of labor.

## What belongs to prior work

The theorem is a finite, balanced, two-answer specialization of established ideas in decision theory, matching and optimal transport. The setting here is a fixed neural intervention table. We offer the explicit tradeoff, certificates, and a way to test their interpretation on the same prompts. We make no priority claim for the optimization or for isolating a single model coordinate.

- [Huang et al., Context-Aware Generative Adversarial Privacy](https://www.mdpi.com/1099-4300/19/12/656) study utility constraints against an observer trying to infer a private attribute. The observer in our optimization is the Bayes guesser.
- [Strack and Yang, Privacy Preserving Signals](https://kaihaoyang.com/wp-content/uploads/2024/09/Privacy-Preserving-Signals.pdf), especially Proposition 2, give a transport formulation for signals with perfect privacy. Compare the chance endpoint with one protected binary partition.
- [Bhagoji, Cullina and Mittal, Lower Bounds on Adversarial Robustness from Optimal Transport](https://proceedings.neurips.cc/paper/2019/file/02bf86214e264535e3412283e817deaa-Paper.pdf) connect binary classification under perturbations to transport and matching. An overlap of acceptable sets is the key graph here as well.
- [García Trillos, Jacobs and Kim, The Multimarginal Optimal Transport Formulation of Adversarial Multiclass Classification](https://www.math.purdue.edu/~jacob225/papers/mot_adversarial_learning.pdf), particularly Propositions 3.5–3.6, give a broader transport formulation. In the binary case compare its singletons and pairs with our fixed amount of paired mass. König's theorem and integral network flow are classical. We give the relevant arguments in full.
- [Shilov et al., Large-scale Neuron Community Discovery Reveals Neuron-Sparse Behaviors in Language Models](https://static.goodfire.ai/neuron-communities/neuron-communities-paper.pdf) motivate the community interventions. Our altered task, checkpoint, sites and endpoint define a separate experiment. This provides no ranking against Goodfire.
- [Rushing and Nanda, Explorations of Self-Repair in Language Models](https://arxiv.org/abs/2402.15390), and [Gong et al., Conditional Co-Ablation](https://arxiv.org/abs/2607.01940), especially §5 of the latter, motivate the distinction between normal activity and a response to damage. The contrast with intact-value replay has precedent.
- [Sun et al., Massive Activations in Large Language Models](https://arxiv.org/abs/2402.17762) study replacement by constants. The comparison does not classify the Qwen coordinate as a massive activation.
- [Variengien and Winsor, Look Before You Leap](https://proceedings.iclr.cc/paper_files/paper/2025/file/ad36c2cfc423e75c6d68d751a955b22e-Paper-Conference.pdf) separate a retrieval request from retrieved content. [Vaidyanathan et al., The Curse of Multiple Mediators](https://arxiv.org/abs/2606.27510) analyze interactions in patching. Both help explain why the request, recipient state, donor answer and joint intervention must be recorded separately.
- The [frozen earlier experiment](https://github.com/LocalSymmetry/hidden-information-book/tree/12b8fae242b26f95a9d2e5a00f23e0434de5a0c2/labs/community) supplies the two groups. This note reuses no prompt from that comparison as confirmation. The reproduction archive includes the exact new prompts, plans, activation summaries, code, certificates and partial Lean check. The Qwen weights remain with their distributor.
