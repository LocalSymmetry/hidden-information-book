# Recounting three published comparisons

[Chapter 17](https://localsymmetry.github.io/hidden-information-book/ch17.html#the-answers-we-gained-and-lost) · [Chapter 18](https://localsymmetry.github.io/hidden-information-book/ch18.html#a-test-on-five-registers) · [Chapter 20](https://localsymmetry.github.io/hidden-information-book/ch20.html#what-we-lost-on-the-test-questions)

A reviewer asked how sure we can be about three tables in the book. This folder works that out from the saved counts. With the packages in [labs/requirements.txt](../requirements.txt) installed, run this from the repository root. It takes about a second.

```sh
python labs/recount/check.py
```

No model runs here. The script can add a sample size, a test or an interval. It cannot tell you whether the original run was sound.

## Registers in Chapter 18

The published summary has rounded percentages and three $p$ values. It leaves out the number of questions. We tried every number from 1 to 1,000. Only **256 questions per split** reproduces all of them, and it allows one division into wins and losses in each row. The [saved totals](../evidence/2026-12-31-ch17-ch18-review/chapter18-extract.json) were recovered later. They agree with every count below.

| Split | `G3` right | `B3` right | Only `G3` / only `B3` | One-sided $p$ | Two-sided $p$ | `B3` against 20% |
|---|---:|---:|---:|---:|---:|---:|
| Same distribution | 54 | 39 | 36 / 21 | 0.0314 | 0.063 | 0.060 |
| New depth | 60 | 31 | 43 / 14 | $7.69\times10^{-5}$ | 0.00015 | 0.0013 |
| New format | 54 | 25 | 39 / 10 | $1.92\times10^{-5}$ | 0.000038 | 0.000015 |

The last column is low because 20% is the wrong yardstick for `B3`. Its mean loss is within 0.013 nats of $\ln9$, the cost of an even guess among nine digits. That guess scores 11.1%. Against this nine-digit baseline, the two-sided binomial tests give $p=0.0458$, $0.618$ and $0.551$ in table order. These comparisons are exploratory, with no adjustment for testing three splits. The script also works out what a guesser would score by [ignoring the order of the swaps](../evidence/2026-12-31-ch17-ch18-review/order-blind-baseline.md). No saved model reached it. The counts of candidates behind that number come from the linked note. We cannot regenerate the questions here, because the generator is not public.

## Answers in Chapter 17

For each of eight comparisons on 500 MMLU-Pro questions, the script runs an exact sign test on the changed answers. The interval comes from the same test. It holds the number of changed answers fixed and bounds the share that were gains.

The [saved answers](../evidence/2026-12-31-ch17-ch18-review/chapter17-extract.json) give right or wrong for 12 models on every question. The script recounts all nine saved comparisons and recomputes each pass or fail from the rule in the [evidence notes](../evidence/2026-12-31-ch17-ch18-review/README.md). All nine agree with the recorded decisions. It also runs the two KL tests that the original program left out. Peak memory was never measured.

## Answers in Chapter 20

[quality.json](quality.json) lists right and wrong answers to the 179 QuALITY questions for two methods, copied from the [public Gnomon archive](https://github.com/LocalSymmetry/gnomon-public/tree/ddbe607a2861a1ee76a21dc91716fd488314bf11). Questions about the same article share context. The script therefore resamples the 12 articles, with all their questions, 20,000 times.

TopK-RMS was saved as totals. Its comparison treats the two scores as separate samples of questions. That ignores the pairing, which would tighten the interval, and the grouping by article, which could widen it.

## What is still missing

- The answers each model gave in the register test. Only totals were saved.
- A test in Chapter 17 that changes the weight on sequence starts and the weight on the early prefix one at a time. The [key comparison](../evidence/2026-12-31-ch17-keys/README.md) changes them together.
- A reading of peak memory for the files in Chapter 17.
- The answers TopK-RMS gave to each QuALITY question.
