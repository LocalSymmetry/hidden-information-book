# Experiments and measurements

What was changed, what stayed fixed and what counted as a success? The comparisons below come from project records. The [source notes](https://localsymmetry.github.io/hidden-information-book/sources.html) link the study plans and amendments. Some earlier runs have only a summary. The [data file](https://localsymmetry.github.io/hidden-information-book/evidence.json) gives the identifiers, reported values and status for each entry.

## How much noise can a measurement tolerate?

[Chapter 6](https://localsymmetry.github.io/hidden-information-book/ch06.html#where-should-five-extra-rows-go) distinguishes the worst amplification across all targets from the value for one interaction. In `STABLE-CUT-04-C` the median across five seeds for that interaction fell from 61.95 at 35 rows to 21.61 at 38 rows. A target private to the first family gave a different ordering. Two stronger predictions about that target [failed](https://localsymmetry.github.io/hidden-information-book/negative-results.html#n12-one-target-and-five-seeds).

## What remains readable after a model changes?

| Record | Design and result | Limit |
|---|---|---|
| `READ-DIGITS-009` | Ten runs on one digit split. After full adaptation the original reader scored 36.35% and a refit reached 78.64%. A frozen-trunk refit reached 97.82%. | The 80% recovery prediction for full adaptation failed. Grouping the original probabilities won on parity. |
| `READ-PAIR-010` | For two pairs of fitted linear corrections, a shared width of 32 gave worst relative squared errors of 1.55024% and 0.00314%. | Isotropic inputs and a matrix calculation. No language task was scored. |

[Inspect the digit experiment](https://localsymmetry.github.io/hidden-information-book/ch14.html#fig-readers) and [the two-reader calculation](https://localsymmetry.github.io/hidden-information-book/ch18.html#theorem-18-3). The [reproduction scripts and per-seed results](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs) are in the book repository.

## Which predictions changed after rounding?

The [Chapter 17 comparison](https://localsymmetry.github.io/hidden-information-book/ch17.html#what-happened-on-the-held-out-questions) used Qwen3-4B, 32,768 calibration tokens, 100,000 scored positions across five domains, WikiText-103 test perplexity and 500 MMLU-Pro questions. Rows 1 through 4 compare the Gnomon encoder with stock llama.cpp at identical serialized byte counts. Row 5 compares a new allocation with uniform `Gnomon v2.1 IQ2_XS` at the same byte count. The last three rows have different file sizes.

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

Which two rows missed the study’s decision criteria? Check the changes in correct answers. One net answer on this test is 0.2 percentage points.

| Row | Gains / losses | Accuracy | Mean margin change in nats | Decision |
|---:|---:|---:|---:|---|
| 1 | 43 / 21 | +4.4 pp | +7.18 | Pass |
| 2 | 49 / 16 | +6.6 pp | +5.30 | Pass |
| 3 | 25 / 6 | +3.8 pp | +0.75 | Pass |
| 4 | 30 / 48 | −3.6 pp | −1.17 | Fail |
| 5 | 41 / 47 | −1.2 pp | −4.15 | Fail |
| 6 | 55 / 39 | +3.2 pp | +10.73 | Pass |
| 7 | 29 / 23 | +1.2 pp | +0.71 | Pass |
| 8 | 18 / 13 | +1.0 pp | +0.52 | Pass |

[Compare rows 4 and 5](https://localsymmetry.github.io/hidden-information-book/negative-results.html#n1-a-lower-loss-and-fewer-correct-answers). Both lost answers. Only row 5 increased mean KL.

## Two passes at the same file size

`LOOP-PQ4-27B-006` covers the `M_9 down_proj` matrices of Qwen3.8-27B. The project reports 183,828,768 serialized bytes for each of seven methods, about 4.125 bits per weight. In a separate packing check, 64 of 64 pages round-tripped at a payload of 4.000 bits per weight. The evaluation used 24 held-out blocks of 512 WikiText-103 tokens, numbered 100 through 123.

The table shows five of the methods. Parentheses give the KL ratio to `TIED_RTN4`. Compare within each column. The public report labels two settings by $\alpha$ without defining it. The last column gives negative log likelihood at $\alpha=1$.

| Method | KL at 0.30 | KL at 1.00 | NLL |
|---|---:|---:|---:|
| `TIED_GPTQ4` | 0.002915 (1.0441) | 0.016159 (1.0350) | 2.842900 |
| `PQ4_MARGINAL` | 0.002801 (1.0031) | 0.015871 (1.0165) | 2.830273 |
| `TIED_RTN4` | 0.002792 (1.0000) | 0.015612 (1.0000) | 2.841512 |
| `TIED_FIT16` | 0.002623 (0.9394) | 0.014727 (0.9433) | 2.841495 |
| `PQ4_Q10_ALT` | 0.002582 (0.9249) | 0.014381 (0.9211) | 2.834613 |

Against `TIED_RTN4` the alternating table gave reported KL comparisons of $p=0.00295$ and $p=0.00972$ in column order. Its NLL difference was $-0.00690$ at $\alpha=1$ ($p=0.0212$). The fitted single table changed NLL by $-0.000017$ ($p=0.417$).

Against `TIED_FIT16` at $\alpha=1$ the alternating table reduced the core output MSE by 3.67%, KL by 2.35% and NLL by 0.00688. The NLL comparison favored it on 19 of 24 blocks. The reported Wilcoxon test gave $p=0.00175$ and the one-sided sign test gave $p=0.00331$. [Chapter 18](https://localsymmetry.github.io/hidden-information-book/ch18.html#what-happened-at-equal-file-size) also reports what changed with a coupled fit.

## What can we keep in a smaller cache?

**`KV-EB-VFREEZE-007`.** The [WikiText-103 table](https://localsymmetry.github.io/hidden-information-book/ch20.html#what-did-the-comparisons-show) reports three middle-region compression ratios on Qwen3-4B. At 4×, 8× and 16×, the combined fit gave perplexities 11.3444, 11.5235 and 12.0751. It beat PA-AM on 23, 24 and 21 of 24 documents. The last count drops to 13 when the control also freezes the stored values.

The two-sided paired Wilcoxon tests use 24 document losses. A baseline check recorded an absolute difference of 0.002723 nats, above the planned tolerance of 0.001 and below the implemented tolerance of 0.01. The combined method used another injection path. These panels had already been inspected.

**`KV-QUALITY-007b`.** Full attention answered 121 of 179 questions correctly. At 10× with passage queries, the project’s PG2 run answered 63 correctly, TopK-RMS 100, PA-AM 103 and the combined method 106. With recent queries the counts were 75, 94, 96 and 91. The 20 records contain only 12 distinct articles. The reported question-level test for PA-AM against PG2 with passage queries ($p=4.71\times10^{-6}$) is descriptive. Resample whole articles for uncertainty.

**`KV-HYBRID-CUT-008`.** At cut 24 in the FP32 core of the hybrid Qwen3.8-27B model, the single-pass attributions to recurrent and cache paths were 83.9% and 16.1% in `M_9`. In `M_8` they were 78.3% and 21.5%. The recurrent path had the larger share on 20 and 22 of 24 blocks, respectively. With the cache frozen in pass two of `M_9`, the shares were 99.99% and 0.00%. Across three passes the cost was 0.00247 nats. [Chapter 20](https://localsymmetry.github.io/hidden-information-book/ch20.html) gives the scoring window and the limits of this intervention.

## A finite message in a frozen decoder

[Chapter 14](https://localsymmetry.github.io/hidden-information-book/ch14.html#can-we-read-a-decoder-s-intermediate-answer) reports `DECODER-MESSAGE-011`. The native swap failed the planned transfer test (40/256). A supervised attention head with marked spans solved 256/256, tying exact table lookup. The separate-chat baseline solved 177/256. Reversing the sentences exposed a separate failure. The [run notes](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/decoder_bridge) include that failure, the example-based repair, controls and intervals.

## When both letters are right and the comparison is wrong

[Chapter 14](https://localsymmetry.github.io/hidden-information-book/ch14.html#can-we-change-one-fact) reports `TWO-BOXES-012`. The selected edit passed 80 of 80 held-out interventions with a matched second letter and 0 of 288 with a conflicting second letter. Of 16 conflict cases tested over all 128 whole-position subsets, eight had no successful subset. [Try the recorded edits](https://localsymmetry.github.io/hidden-information-book/labs/two-boxes.html) or [recheck the data](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/boundary). The claim concerns restricted first-token choices on one template.

## The letter and its spelling

[Chapter 14](https://localsymmetry.github.io/hidden-information-book/ch14.html#where-was-the-letter) reports `ROLE-014E`. On 512 new prompts, recomputing coordinate 138 with the other 65 at recipient values under suppression took exact first-token hits from 5 to 401. After trimming spaces they went from 459 to 401. The [drawer lab](https://localsymmetry.github.io/hidden-information-book/labs/feature-role.html) and [technical account](https://localsymmetry.github.io/hidden-information-book/feature-roles.html) separate this sample from the swap and recovery tests.

## Two answers from the same cache

[Chapter 18](https://localsymmetry.github.io/hidden-information-book/ch18.html#what-must-stay-available-until-the-sign-arrives) reports `SIGN-018B`. On the fresh addition families, borrowed values produced both target answers in 105/144 cases, compared with 41/144 for a joint key and value edit. The second expression was supplied. [Inspect the original pairs and the scoring rule](https://localsymmetry.github.io/hidden-information-book/records.html#glimmer-before-the-sign).

## Can two writes cancel?

[Chapter 18](https://localsymmetry.github.io/hidden-information-book/ch18.html#what-should-we-measure-on-each-pass) reports `LOOP-018C`. For Ouro-1.4B on 16 versus 25, the final position's contribution on pass one was −0.01507. The full pass gave +0.04350. In a separate finite comparison on 32 fitting pairs the sum of the worst full-loss changes was about +74.4 millionths of a nat per view. Holding the answer key fixed through all four runs gave −609.9. The [record](https://localsymmetry.github.io/hidden-information-book/records.html#ouro-in-four-passes) distinguishes the local derivative, the finite changes and the normalized-exit resets.

## How good was the last pass alone?

[Chapter 18](https://localsymmetry.github.io/hidden-information-book/ch18.html#can-the-last-pass-do-the-job-alone) reports `LOOP-018D`. The [continuous bound](https://github.com/LocalSymmetry/gnomon-public/tree/main/results/loop-composition) covers every last strength on 8,448 stored inputs. The comparison on 64 two-digit pairs used eight related views per pair. The last-only mixture, switch and aligned clean average made 434, 453 and 512 correct A/B choices respectively. The comparison is retrospective. It does not test a general ability to improve on new questions.

## Can the common prediction change its mind?

[Chapter 18](https://localsymmetry.github.io/hidden-information-book/ch18.html#when-can-a-different-choice-win) reports `LOOP-018E`. On 64 of 64 main pairs the larger geometric mean of the two aligned clean probabilities exceeded one half. On 7 of 32 fitting pairs both geometric means were below one half. The [interval calculation](https://github.com/LocalSymmetry/gnomon-public/blob/main/results/loop-composition/code/common_choice.py) uses the unedited margins. It tests feasibility without labels. It checks correctness separately.

## What if A and B lose probability together?

[Figure 18.5](https://localsymmetry.github.io/hidden-information-book/ch18.html#fig-mass_room) reports `LOOP-018F`. On 64 stored groups of eight views, suppose each view retains the same fraction of its A/B mass. At 100%, 99%, 95% and 90%, respectively 64, 38, one and zero groups admit a common conditional prediction protecting both mean losses on either answer. The lone pair at 95% is 25 versus 36. The [interval calculation](https://github.com/LocalSymmetry/gnomon-public/blob/main/results/loop-composition/code/mass_room.py) checks 101 retention settings on all 160 groups. These are hypothetical changes to probabilities, with no additional model executions.
