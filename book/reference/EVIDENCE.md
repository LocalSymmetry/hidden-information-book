# Experiments and measurements

What was changed, what stayed fixed and what counted as a success? The comparisons below come from project records. The [source notes](https://localsymmetry.github.io/hidden-information-book/sources.html) link the study plans and amendments. Some earlier runs have only a summary. The [data file](https://localsymmetry.github.io/hidden-information-book/evidence.json) gives the identifiers, reported values and status for each entry.

## How much noise can a measurement tolerate?

[Chapter 6](https://localsymmetry.github.io/hidden-information-book/study01.html#five-extra-rows) distinguishes the worst amplification across all targets from the value for one interaction. In `STABLE-CUT-04-C` the median across five seeds for that interaction fell from 61.95 at 35 rows to 21.61 at 38 rows. A target private to the first family gave a different ordering. Two stronger predictions about that target [failed](https://localsymmetry.github.io/hidden-information-book/negative-results.html#n12-one-target-and-five-seeds).

## When does a hidden layer add nothing?

[Chapter 9](https://localsymmetry.github.io/hidden-information-book/ch09.html#a-trained-network-with-a-blind-spot) reports `COMPARE-DIGITS-013`. Nine small models compared two handwritten digits from the difference of their images, with every pair shown in both orders. Over ten starts, one bias-free hidden layer of ReLU, SiLU or GELU units had a median test log loss between 0.429 and 0.430. Logistic regression had 0.427. Biases, a second layer, tanh or a gate brought it to between 0.182 and 0.227. The proof predicts the tie. The size of the gains belongs to this dataset. The [script and all ninety fits](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/comparison) are in the repository.

## What remains readable after a model changes?

| Record | Design and result | Limit |
|---|---|---|
| `READ-DIGITS-009` | Ten runs on one digit split. After full adaptation the adapted model’s own digit score was 36.35% and a refit reached 78.64%, against 97.82% originally. A frozen-trunk refit also reached 97.82%. That is a sanity check, because the frozen layer never changed. | The 80% recovery prediction for full adaptation failed. Grouping the original probabilities won on parity. |
| `READ-PAIR-010` | For two pairs of fitted linear corrections, a shared width of 32 gave worst relative squared errors of 1.55024% and 0.00314%. | Isotropic inputs and a matrix calculation. No language task was scored. |

[Inspect the digit experiment](https://localsymmetry.github.io/hidden-information-book/ch14.html#fig-readers) and [the two-reader calculation](https://localsymmetry.github.io/hidden-information-book/study11.html#theorem-18-3). The [reproduction scripts and per-seed results](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs) are in the book repository.

## Which predictions changed after rounding?

The [Chapter 17 comparison](https://localsymmetry.github.io/hidden-information-book/ch17.html#the-answers-we-gained-and-lost) used Qwen3-4B, 32,768 calibration tokens, 100,000 scored positions across five domains, WikiText-103 test perplexity and 500 MMLU-Pro questions. Rows 1 through 4 compare the Gnomon encoder with stock llama.cpp at identical serialized byte counts. Row 5 compares a new allocation with uniform `Gnomon v2.1 IQ2_XS` at the same byte count. The last three rows have different file sizes.

| Row | Record and comparator | Change in bytes |
|---:|---|---:|
| 1 | `Q-SINK-IQ2XXS-001` · Stock `L_IQ2_XXS`, 1.241 GB | 0 |
| 2 | `Q-SINK-IQ2XS-002` · Stock `L_IQ2_XS`, 1.348 GB | 0 |
| 3 | `Q-SINK-Q4KM-003` · Stock `L_Q4_K_M`, 2.491 GB | 0 |
| 4 | `Q-SINK-IQ3XXS-004-FAIL` · Stock `L_IQ3_XXS`, 1.664 GB | 0 |
| 5 | `Q-RD-MILP-005-FAIL` · Uniform `IQ2_XS` | 0 |
| 6 | `Q-SINK-U-IQ2XXS` · Unsloth `UD_IQ2_XXS` | −8.7 MB |
| 7 | `Q-SINK-U-IQ3XXS` · Unsloth `UD_IQ3_XXS` | −4.2 MB |
| 8 | `Q-SINK-U-Q4KM` · Unsloth `UD_Q4_K_XL` | −49.1 MB |

Positive reductions mean lower KL. Brackets give the reported 95% intervals in percent. The tail statistic, `CVaR95`, averages the worst 5%. For perplexity a negative change is better.

| Row | Mean KL reduction | Tail reduction | Perplexity change |
|---:|---:|---:|---:|
| 1 | 37.96% [33.0, 42.9] | 26.54% | −20.55% |
| 2 | 25.00% [23.4, 26.7] | 12.61% | −6.90% |
| 3 | 21.47% [19.0, 23.9] | 18.32% | −4.00% |
| 4 | 25.10% [23.6, 26.6] | 19.65% | −3.71% |
| 5 | −9.16% [−10.7, −7.6] | −5.88% | −5.09% |
| 6 | 40.11% [34.8, 45.3] | 29.78% | −25.92% |
| 7 | 30.83% [29.5, 32.2] | 25.78% | −8.96% |
| 8 | 16.01% [13.3, 18.7] | 15.54% | −1.83% |

Row 5 is mixed. Token KL and its tail favor the uniform encoder. Perplexity favors the allocator, at 18.40 against 19.38. In the two KL columns a minus sign means worse. In the perplexity column it means better. The [saved results](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/README.md) confirm all three.

Which two rows missed the study’s decision criteria? Check the changes in correct answers. One net answer on this test is 0.2 percentage points.

| Row | Accuracy, ours and theirs | Gains / losses | Change, points | Two-sided $p$ | Mean margin change in nats | Recorded decision |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 14.6%, 10.2% | 43 / 21 | +4.4 [1.1, 7.3] | 0.0081 | +7.18 | Pass |
| 2 | 16.4%, 9.8% | 49 / 16 | +6.6 [3.4, 9.2] | 0.00005 | +5.30 | Pass |
| 3 | 26.0%, 22.2% | 25 / 6 | +3.8 [1.6, 5.3] | 0.0009 | +0.75 | Pass |
| 4 | 21.4%, 25.0% | 30 / 48 | −3.6 [−7.0, 0.1] | 0.054 | −1.17 | Fail |
| 5 | 15.2%, 16.4% | 41 / 47 | −1.2 [−5.0, 2.7] | 0.59 | −4.15 | Fail |
| 6 | 14.6%, 11.4% | 55 / 39 | +3.2 [−0.8, 7.0] | 0.12 | +10.73 | Pass |
| 7 | 21.4%, 20.2% | 29 / 23 | +1.2 [−1.8, 4.1] | 0.49 | +0.71 | Pass |
| 8 | 26.0%, 25.0% | 18 / 13 | +1.0 [−1.4, 3.2] | 0.47 | +0.52 | Pass |

The intervals and $p$ values come from an exact sign test on the changed answers. We [added them](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/recount) after the study. The [saved results](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/README.md) give right or wrong for every question, and the rule behind each decision. [Chapter 17](https://localsymmetry.github.io/hidden-information-book/ch17.html#the-answers-we-gained-and-lost) lists its limits. The scoring program never tested peak memory. Rows 6 to 8 passed, and their intervals allow no change or a small loss.

Guessing scores a little over 10% on this benchmark. The comparators in rows 1, 2 and 6 were no better than that. The scorer read answer letters from the 64 likeliest tokens and gave a missing letter −30 nats. Do not compare these accuracies with an ordinary MMLU-Pro leaderboard. The [scoring audit](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/mmlu-scoring-audit.md) explains why.

[Compare rows 4 and 5](https://localsymmetry.github.io/hidden-information-book/negative-results.html#n1-a-lower-loss-and-fewer-correct-answers). Both lost answers. Only row 5 increased mean KL.

## Which change repaired the keys?

[Chapter 17](https://localsymmetry.github.io/hidden-information-book/ch17.html#which-change-helped) reports `Q-SINK-KEYS-006`. Six files of equal size differed only in their 36 key projections. At a damping of 0.05, neither change gave a KL of 0.66402 on `V`. The start and prefix mixture alone gave 0.47247, shrinkage alone 0.54361 and both together 0.46996. The stock file gave 0.55493. On 13 further texts the same rows gave 0.78596, 0.52203, 0.62186, 0.52080 and 0.62780.

The mixture helped on every text. Shrinkage added nothing we could measure once the mixture was in place. The mixture changes the weight on position zero, the weight on positions 1 through 3 and the number of fresh contexts together, so the test cannot credit position zero alone. It used no reserved text and no test questions. [Recount it from the KL of each text](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/evidence/2026-12-31-ch17-keys).

## A control that guessed among nine digits

[Chapter 18](https://localsymmetry.github.io/hidden-information-book/ch18.html#a-test-on-five-registers) reports `LOOP-018A`. On the five-register task the recurrent model `G3` scored 21.1%, 23.4% and 21.1%. The control `B3` scored 15.2%, 12.1% and 9.8%. Each split has 256 questions. The reported $p$ values of 0.0314, $7.69\times10^{-5}$ and $1.92\times10^{-5}$ were one-sided.

The mean loss of `B3` was 2.185, 2.206 and 2.198 nats. An even guess among nine digits costs $\ln9\approx2.197$ and scores 11.1%. Guessing among the five digits in the question scores 20%. A guesser who sees which registers are swapped and ignores the order would expect [28.6%, 25.9% and 28.4%](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/order-blind-baseline.md). Neither model reached those levels. The comparison shows a weak control. It gives no evidence that `G3` follows the swaps. The [saved results](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/chapter18-extract.json) hold totals and paired counts. The individual answers were not saved.

## Two passes at the same file size

We withdrew the model comparison `LOOP-PQ4-27B-006` from the results in this edition. The settings in our surviving record cannot be reconstructed. [Lab G](https://localsymmetry.github.io/hidden-information-book/study11.html#lab-g) checks the 17-weight example, including the bytes occupied by its indices. It makes no measurement of language-model accuracy.

## What can we keep in a smaller cache?

**`KV-EB-VFREEZE-007`.** The [WikiText-103 table](https://localsymmetry.github.io/hidden-information-book/ch20.html#what-we-lost-on-the-test-questions) reports three middle-region compression ratios on Qwen3-4B. At 4×, 8× and 16×, the combined fit gave perplexities 11.3444, 11.5235 and 12.0751. It beat PA-AM on 23, 24 and 21 of 24 documents. The last count drops to 13 when the control also freezes the stored values.

The two-sided paired Wilcoxon tests use 24 document losses. A baseline check recorded an absolute difference of 0.002723 nats, above the planned tolerance of 0.001 and below the implemented tolerance of 0.01. The combined method used another injection path. These panels had already been inspected.

**`KV-QUALITY-007b`.** Full attention answered 121 of 179 questions correctly. At 10× with passage queries, the project’s PG2 run answered 63 correctly, TopK-RMS 100, PA-AM 103 and the combined method 106. With recent queries the counts were 75, 94, 96 and 91. The 20 records contain only 12 distinct articles. The PG2 run is a failed reproduction and a poor baseline. On Pythia-160M at 4× it reached a perplexity of 228.9 million, where keeping the most recent slots gave 29.00. The reported question-level test for PA-AM against PG2 with passage queries ($p=4.71\times10^{-6}$) therefore says little. Against TopK-RMS the combined method’s differences were +6, +6, −3 and +3 correct answers out of 179. The [95% intervals](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/recount) all include zero, and the widest run from −22 to 24.

**`KV-HYBRID-CUT-008`.** At cut 24 in the FP32 core of the hybrid Qwen3.8-27B model, the single-pass attributions to recurrent and cache paths were 83.9% and 16.1% in `M_9`. In `M_8` they were 78.3% and 21.5%. The recurrent path had the larger share on 20 and 22 of 24 blocks, respectively. With the cache frozen in pass two of `M_9`, the shares were 99.99% and 0.00%. Across three passes the cost was 0.00247 nats. [Chapter 20](https://localsymmetry.github.io/hidden-information-book/ch20.html) gives the scoring window and the limits of this intervention.

## A finite message in a frozen decoder

[Chapter 14](https://localsymmetry.github.io/hidden-information-book/study03.html#an-intermediate-letter-in-a-decoder) reports `DECODER-MESSAGE-011`. The native swap failed the planned transfer test (40/256). A supervised attention head with marked spans solved 256/256, tying exact table lookup. The separate-chat baseline solved 177/256. Reversing the sentences exposed a separate failure. The [run notes](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/decoder_bridge) include that failure, the example-based repair, controls and intervals.

## When both letters are right and the comparison is wrong

[Chapter 14](https://localsymmetry.github.io/hidden-information-book/study03.html#can-we-change-one-fact) reports `TWO-BOXES-012`. The selected edit passed 80 of 80 held-out interventions with a matched second letter and 0 of 288 with a conflicting second letter. Of 16 conflict cases tested over all 128 whole-position subsets, eight had no successful subset. [Try the recorded edits](https://localsymmetry.github.io/hidden-information-book/labs/two-boxes.html) or [recheck the data](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/boundary). The claim concerns restricted first-token choices on one template.

## The letter and its spelling

[Chapter 14](https://localsymmetry.github.io/hidden-information-book/study04.html#the-letter-and-its-spelling) reports `ROLE-014E`. On 512 new prompts, recomputing coordinate 138 with the other 65 at recipient values under suppression took exact first-token hits from 5 to 401. After trimming spaces they went from 459 to 401. The [drawer lab](https://localsymmetry.github.io/hidden-information-book/labs/feature-role.html) and [technical account](https://localsymmetry.github.io/hidden-information-book/feature-roles.html) separate this sample from the swap and recovery tests.

## Two answers from the same cache

[Chapter 18](https://localsymmetry.github.io/hidden-information-book/study12.html#the-information-needed-before-the-sign) reports `SIGN-018B`. On the fresh addition families, borrowed values produced both target answers in 105/144 cases, compared with 41/144 for a joint key and value edit. The second expression was supplied. [Inspect the original pairs and the scoring rule](https://localsymmetry.github.io/hidden-information-book/records.html#glimmer-before-the-sign).

## Can two writes cancel?

[Chapter 18](https://localsymmetry.github.io/hidden-information-book/study13.html#a-measurement-at-every-position) reports `LOOP-018C`. For Ouro-1.4B on 16 versus 25, the final position's contribution on pass one was −0.01507. The full pass gave +0.04350. In a separate finite comparison on 32 fitting pairs the sum of the worst full-loss changes was about +74.4 millionths of a nat per view. Holding the answer key fixed through all four runs gave −609.9. The [record](https://localsymmetry.github.io/hidden-information-book/records.html#ouro-in-four-passes) distinguishes the local derivative, the finite changes and the normalized-exit resets.

## How good was the last pass alone?

[Chapter 18](https://localsymmetry.github.io/hidden-information-book/study14.html#can-the-last-pass-do-the-job-alone) reports `LOOP-018D`. The [continuous bound](https://github.com/LocalSymmetry/gnomon-public/tree/main/results/loop-composition) covers every last strength on 8,448 stored inputs. The comparison on 64 two-digit pairs used eight related views per pair. The last-only mixture, switch and aligned clean average made 434, 453 and 512 correct A/B choices respectively. The comparison is retrospective. It does not test a general ability to improve on new questions.

## Can the common prediction change its mind?

[Chapter 18](https://localsymmetry.github.io/hidden-information-book/study14.html#when-can-a-different-choice-win) reports `LOOP-018E`. On 64 of 64 main pairs the larger geometric mean of the two aligned clean probabilities exceeded one half. On 7 of 32 fitting pairs both geometric means were below one half. The [interval calculation](https://github.com/LocalSymmetry/gnomon-public/blob/main/results/loop-composition/code/common_choice.py) uses the unedited margins. It tests feasibility without labels. It checks correctness separately.

## What if A and B lose probability together?

[Figure 18.5](https://localsymmetry.github.io/hidden-information-book/study14.html#fig-mass_room) reports `LOOP-018F`. On 64 stored groups of eight views, suppose each view retains the same fraction of its A/B mass. At 100%, 99%, 95% and 90%, respectively 64, 38, one and zero groups admit a common conditional prediction protecting both mean losses on either answer. The lone pair at 95% is 25 versus 36. The [interval calculation](https://github.com/LocalSymmetry/gnomon-public/blob/main/results/loop-composition/code/mass_room.py) checks 101 retention settings on all 160 groups. These are hypothetical changes to probabilities, with no additional model executions.
