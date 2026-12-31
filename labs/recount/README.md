# Recounting three published comparisons

[Chapter 17](https://localsymmetry.github.io/hidden-information-book/ch17.html#the-answers-we-gained-and-lost) · [Chapter 18](https://localsymmetry.github.io/hidden-information-book/ch18.html#a-test-on-five-registers) · [Chapter 20](https://localsymmetry.github.io/hidden-information-book/ch20.html#what-we-lost-on-the-test-questions)

A reviewer asked how sure we can be about three tables in the book. This folder works that out from the saved counts. With the packages in [labs/requirements.txt](../requirements.txt) installed, run this from the repository root. It takes about a second.

```sh
python labs/recount/check.py
```

No model runs here. The script can add a sample size, a test or an interval. It cannot tell you whether the original run was sound.

## Registers in Chapter 18

The surviving summary has rounded percentages and three $p$ values. It leaves out the number of questions. We tried every number from 1 to 1,000. The smallest that can produce all six percentages is **256 questions per split**. It is also the only one that reproduces the three $p$ values to three digits, and in each row it allows exactly one division into wins and losses. Those $p$ values were one-sided. The calculation assumes an exact sign test on the changed answers. That assumption, and so the count of 256, is inferred.

| Split | `G3` right | `B3` right | Only `G3` / only `B3` | One-sided $p$ | Two-sided $p$ | `B3` against 20% |
|---|---:|---:|---:|---:|---:|---:|
| Same distribution | 54 | 39 | 36 / 21 | 0.0314 | 0.063 | 0.060 |
| New depth | 60 | 31 | 43 / 14 | $7.69\times10^{-5}$ | 0.00015 | 0.0013 |
| New format | 54 | 25 | 39 / 10 | $1.92\times10^{-5}$ | 0.000038 | 0.000015 |

## Answers in Chapter 17

For each of eight comparisons on 500 MMLU-Pro questions, the script runs an exact sign test on the changed answers. The interval comes from the same test. It holds the number of changed answers fixed and bounds the share that were gains. The absolute accuracies and the wording of the pass rule are missing from the public records, so the script cannot recompute a pass or a fail.

## Answers in Chapter 20

[quality.json](quality.json) lists right and wrong answers to the 179 QuALITY questions for two methods, copied from the [public Gnomon archive](https://github.com/LocalSymmetry/gnomon-public/tree/ddbe607a2861a1ee76a21dc91716fd488314bf11). Questions about the same article share context. The script therefore resamples the 12 articles, with all their questions, 20,000 times.

TopK-RMS was saved as totals. Its comparison treats the two scores as separate samples of questions. That ignores the pairing, which would tighten the interval, and the grouping by article, which could widen it.

## What is still missing

- The answers and the loss for `B3` in the register test. They would show whether it named digits outside the five registers.
- The two missing runs in the Chapter 17 test of reweighting against shrinkage.
- The log behind the 5.09% perplexity change for the bit allocator. We could not confirm its sign.
- The answers TopK-RMS gave to each QuALITY question.
