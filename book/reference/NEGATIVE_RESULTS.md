# Failed predictions and counterexamples

On one multiple-choice test, a change to the model lowered the average prediction loss and cost it 18 correct answers. Which result should decide whether to keep the change? It depends on what the test was meant to protect.

A failed gate is a missed acceptance condition. An exploratory comparison may also go against a prediction. Both depend on what was measured. A mathematical counterexample has a different force. A single admissible case settles the proposed universal statement.

## What changed in the experiments?

### N1 · A lower loss and fewer correct answers

The `IQ3_XXS` encoder for Qwen3-4B used the same number of bytes as the stock encoder. It reduced mean token KL by 25.10% and WikiText-103 perplexity by 3.71%. On 500 MMLU-Pro questions it gained 30 answers and lost 48, a drop of 3.6 percentage points. The mean margin fell by 1.17 nats. Accuracy went from 25.0% to 21.4%. The [plan](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/README.md) allowed a loss of at most 0.50 points, and a fall in the mean margin of at most 0.030 nats. The file failed both checks. The two-sided paired sign test gave $p=0.0535$.

[Chapter 17](https://localsymmetry.github.io/hidden-information-book/ch17.html#theorem-17-2) calculates exactly how little KL divergence can suffice to change a winner. For probabilities $(0.52,0.45,0.03)$, moving just the first two to a tie takes about 0.00253 nats.

### N2 · The allocation that won on a surrogate

At the same byte budget, `Gnomon-RD` raised held-out KL from 0.45781 to 0.49972 against uniform `Gnomon v2.1 IQ2_XS` on Qwen3-4B. The reported increase was 9.16%. On MMLU-Pro it gained 41 answers and lost 47, a drop of 1.2 points that a sign test cannot distinguish from no change ($p=0.59$). Its WikiText-103 perplexity was 5.09% **lower**, 18.40 against 19.38, which favors the allocator. We left that figure out of earlier versions of this page. The [saved results](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/README.md) confirm it, so read the result as mixed. The allocator also beat the stock file of the same size, with 18.13% lower KL and 76 correct answers against 49. The `RD_at_U_UD_IQ3_XXS` comparison lost 5.6 points. The two 27B three-tier reallocations raised validation KL by 16.87% and 12.92%.

[Theorem 17.3](https://localsymmetry.github.io/hidden-information-book/ch17.html#theorem-17-3) needs a uniform bound on the surrogate error. Two things to check are errors in the per-tensor estimates and interactions between tensors. A rise in KL alone cannot tell us how much each contributed.

### N3 · A coordinate change before rounding

On Qwen3-4B with the native `IQ2_XS` encoder, WikiText-103 perplexity rose 7.84% after a SwiGLU permutation and 0.43% after RMS equalization. The increases for norm folding, signed Paley and block Hadamard were 288.7%, 283.3% and 1,362.6%. In the last three cases the file also grew by 0.778 GB. [Chapter 16](https://localsymmetry.github.io/hidden-information-book/ch16.html#stored-numbers-and-file-formats) explains how grouping and weight tying affect the comparison. The separate PyTorch test used a different encoder.

### N4 · Rounding a continuous repair

A ridge correction to `down_proj` in the Qwen3-4B `PA-AM` test had to pass through a second discrete choice. After projection onto the `IQ2_XS` codebook, validation KL rose from 0.35524 to 0.39048. Measure the exported weights. [Figure 16.1](https://localsymmetry.github.io/hidden-information-book/ch16.html#fig-quantizer_grid) gives a one-weight example of a changed decision.

### N5 · A three-bit method that took 4.58 bits

Alternating two stochastic three-bit approximations reduced excess negative log likelihood by 81.2% relative to the tied three-bit baseline in `EXT-14A`. Packing the two tables took 4.58 bits per weight. The resulting KL was about 4.5 times that of ordinary four-bit rounding at 4.00 bits per weight. [Chapter 18](https://localsymmetry.github.io/hidden-information-book/study11.html#theorem-18-1) asks what two tables can do when they share one index.

### N6 · A new path through the model

On the revised five-register problem, a DeltaNet side channel raised the suffix-transfer score from zero to 0.496 under the freezing protocol. The model outscored its matched control on three splits, with 21.1% to 23.4% against 9.8% to 15.2%. The control behaved like a guess among nine digits, which scores 11.1%. A guesser who sees which registers are swapped and ignores the order would expect 25.9% to 28.6%. No model in the saved results reached that level. The gap therefore shows a weak control and gives no evidence for the new path. Disabling that channel at test time caused no reported drop in accuracy. The two reported scores were 23.4% and 21.1%. Two passes reached 22.7%, compared with 21.1% at four. The loss stayed slightly above $\ln 5$, the cost of an even guess among the five digits.

[Chapter 18](https://localsymmetry.github.io/hidden-information-book/ch18.html#a-test-on-five-registers) separates transmitting a signal from showing that the predictor uses it to compose register swaps. The [saved results](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/README.md) give 256 questions per split and the paired totals. The individual answers were never saved.

### N7 · A shortcut in the register generator

Both `B3` and `G3` scored 100% on the original and reformatted tests and 0% when the depth changed. In the first generator a requested register could inherit the first printed digit whenever the number of hops was smaller than the number of variables. [Chapter 13](https://localsymmetry.github.io/hidden-information-book/ch13.html) works through the shortcut. The depth change broke it.

### N8 · A numerical control as large as the effect

In the `EXT-13` precision check, the intended change was about 0.004 per element. Near one, the upward spacing between BF16 numbers is 0.0078125. Even with no intervention the two calculations disagreed. Recomputing the measured core in FP32 reduced the reported control from about 1.34 to 0.0030 in `M_9` and 0.0015 in `M_8`. The estimated interaction fell from 1.34 to $8.3\times10^{-6}$. [Problem 4.3](https://localsymmetry.github.io/hidden-information-book/part4-problems.html) checks the arithmetic. The underlying traces are unavailable here.

### N9 · The price of recording position

The position features used four bins for the first, second, third and later words. Compare the two classifiers on the original inputs before measuring the effect of a change to those inputs.

| Test | Original inputs | After the change |
|---|---|---|
| TREC | The position model alone was right 23 times and the bag alone 20 times. | Adding “please” reduced the position count from 424 to 222 and the bag count from 421 to 419. |
| Banking77 | On the balanced training run the corresponding counts were 111 and 257. Position started 4.74 percentage points behind. | With “please” the position count fell from 2,150 to 2,058 and the bag count from 2,296 to 2,289. |
| MNIST | The richer patch summary gave 934 correct, the simpler one 927. | A one-pixel shift gave 925 and 926. |

[Chapter 3](https://localsymmetry.github.io/hidden-information-book/ch03.html#fig-fig02_sandwich) calculates the paired tests. The Banking77 value $p=1.85\times10^{-14}$ compares the classifiers on the original requests.

### N10 · When a local fit travels too far

A single-anchor fit matches attention near one query. The [earlier GPT-2 summary](https://github.com/LocalSymmetry/hidden-information-book/blob/d81928ffd05d4227e63eddef6238c370702af100/scripts/build_site.py) reported worse results than sparse controls in layers 5 and 10. It gave relative improvements from −105% to −3,935% and from −469% to −2,899%, respectively. The percentages alone give no absolute error.

[Chapter 19](https://localsymmetry.github.io/hidden-information-book/ch19.html#a-limit-of-the-span-test) distinguishes a bound for one query from the empirical choice of a median span cutoff of 8. A match at the anchor supplies no uniform guarantee far from it.

### N11 · Two paired tables, two directions of change

Take the two targets 0 and 1 in [Lab G](https://localsymmetry.github.io/hidden-information-book/study11.html#lab-g). The fitted tables reproduce both. Swap the tables and the two predictions exchange places. The squared error rises from zero to 2, above the best tied error of $1/2$. This is an exact counterexample to the claim that one should always alternate the tables in either order.

We withdrew the previous model comparison in this entry. [Our evidence notes](https://localsymmetry.github.io/hidden-information-book/evidence.html#two-passes-at-the-same-file-size) explain the change.

### N12 · One target and five seeds

[Chapter 6](https://localsymmetry.github.io/hidden-information-book/study01.html#five-extra-rows) compares two allocations on a target private to the first family of sensors. In `STABLE-CUT-04`, part C, the median paired amplification ratio of the 38-row to the 35-row design was 1.458. That cleared the primary threshold of one. The stronger predictions missed. The median was below two and only three of five seeds had ratios above one.

### N13 · Finding the control that changes just one choice

At 16× compression of the middle region, the combined fit in [Chapter 20](https://localsymmetry.github.io/hidden-information-book/ch20.html#what-we-lost-on-the-test-questions) beat PA-AM on 21 of 24 documents. Against a method that also froze the values but selected by RMS, it won on 13 of 24 documents. The two-sided Wilcoxon test gave $p=0.143$ for that comparison. The evidence isolates the contribution of the selection rule less clearly than the first comparison suggests.

### N14 · A loop that lost to the unedited model

On the [64 two-digit pairs in Chapter 18](https://localsymmetry.github.io/hidden-information-book/study14.html#the-control-that-won), a rule that could switch to early writes beat a last-only adapter by 19 choices. Both methods saw eight versions of each question. Simply aligning the eight unedited margins and averaging them beat the switch by 59 choices. The switch selected the loop on 43 of 64 pairs, then on none of 16 pairs with different wording. A reduction in worst-case loss against one fitted plan leaves open how good an inexpensive output rule can be.

## Seven counterexamples to try

| Claim to test | A case to compute |
|---|---|
| The largest-fiber count obeys the Shannon inequality. | On $(0,0),(1,0),(0,1)$, losing both coordinates costs $\log_2 3$ bits, less than the sum of the two single costs. [Chapter 4](https://localsymmetry.github.io/hidden-information-book/ch04.html#two-ways-to-count-a-loss) derives the Shannon inequality separately. |
| A larger dilation span rules out any finite collision. | For $s>0$ take $f(s)=s^{1.3}\exp(\cos(2\pi\log_2 s))$. It has infinitely many log frequencies but $f(2s)=2^{1.3}f(s)$. [Chapter 8](https://localsymmetry.github.io/hidden-information-book/ch08.html#the-smoothness-assumption) removes even the proportional pair. |
| Enough ReLU layers can distinguish every pair of radii. | On a ray, $2F(v)-F(2v)=0$ for every bias-free ReLU network. [Figure 9.1](https://localsymmetry.github.io/hidden-information-book/ch09.html#fig-ray_wall) shows what a second layer does change. |
| A full-rank continuum guarantees a full-rank grid. | On the seven points in [Chapter 10](https://localsymmetry.github.io/hidden-information-book/ch10.html#the-width-of-the-useful-interval), a symmetric grid containing zero with step $\Delta$ and at least two positive samples gives rank 5 for $0<b\le\Delta$. The continuous family has rank 7. |
| Doubling a weight before rounding makes no difference. | With codewords $-1,0,1$, [Figure 16.1](https://localsymmetry.github.io/hidden-information-book/ch16.html#fig-quantizer_grid) gives $Q(0.4)=0$ and $Q(0.8)/2=0.5$. |
| The ordinary derivative detects every nonconstant polynomial. | Over $\mathbb F_2$, $X^2$ has zero derivative and second Hasse coefficient one. [Study 1](https://localsymmetry.github.io/hidden-information-book/study01.html#polynomial-values-and-multiplicities) expands the shift. |
| Eight shared value rows suffice for any 32 retrievals. | With orthonormal values and score 10 on each matching key, the RMS error is at least 0.8648 to four decimal places. [Chapter 21](https://localsymmetry.github.io/hidden-information-book/ch21.html#fig-needles) constructs a softmax cache attaining the bound. An arbitrary nonlinear decoder lies outside this argument. |
