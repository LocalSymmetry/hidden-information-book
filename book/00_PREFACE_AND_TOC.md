# Hidden Information
## What Data, Neural Networks, and Transformers Can and Cannot See

*LocalSymmetry · Gnomon Research Series · Second edition*

## Preface

### Why this book exists

It’s Tuesday afternoon. Your bank’s model missed an account it should have flagged. Do you change a line of SQL or retrain overnight?

Compare two accounts that need opposite decisions. If the model sees identical inputs, fix the query. Training alone can’t separate them.

How can we tell what a model *can’t see* from what it *hasn’t learned yet*?

## Four reading tracks

Pick the problem closest to yours. Try the example first, then read the chapters that explain it.

| Your work | A first check | Chapters |
|---|---|---|
| **Data pipelines** | [Swap two purchase amounts](https://localsymmetry.github.io/hidden-information-book/ch01.html#fig-fig01_fibers). Can the decision change while the SQL report stays the same? | [1–6](https://localsymmetry.github.io/hidden-information-book/ch01.html), then [13–14](https://localsymmetry.github.io/hidden-information-book/ch13.html) |
| **Neural networks** | [Advance the training clock](https://localsymmetry.github.io/hidden-information-book/ch12.html#fig-learning_modes). Which error shrinks slowly? Which one never moves? | [1](https://localsymmetry.github.io/hidden-information-book/ch01.html), [4](https://localsymmetry.github.io/hidden-information-book/ch04.html), then [6–14](https://localsymmetry.github.io/hidden-information-book/ch06.html) |
| **Model compression** | [Compare two ways to compress a model](https://localsymmetry.github.io/hidden-information-book/ch17.html#fig-fig06_attention_sink). How many right answers turned into wrong ones? | [1](https://localsymmetry.github.io/hidden-information-book/ch01.html), [6](https://localsymmetry.github.io/hidden-information-book/ch06.html), [10](https://localsymmetry.github.io/hidden-information-book/ch10.html), then [14–18](https://localsymmetry.github.io/hidden-information-book/ch14.html) |
| **Transformer memory** | [Swap two stored values](https://localsymmetry.github.io/hidden-information-book/ch20.html#fig-cache_swap). Which query reveals the swap? | [19–21](https://localsymmetry.github.io/hidden-information-book/ch19.html), with [1](https://localsymmetry.github.io/hidden-information-book/ch01.html), [6](https://localsymmetry.github.io/hidden-information-book/ch06.html) and [15](https://localsymmetry.github.io/hidden-information-book/ch15.html) for background |

## How to use this book

**At work**, start with a chapter’s opening example. Predict what will change in the figure, then try the test on two cases of your own. Read the proof to see which assumptions matter.

**For a course**, start with [Chapter 1](https://localsymmetry.github.io/hidden-information-book/ch01.html) and work with a pencil. Each chapter has an [illustrated guide](https://localsymmetry.github.io/hidden-information-book/glossary.html) with a question and a worked answer. Each part ends with four problems and their solutions.

**What you’ll need.** For the account and river examples you can start with sums and comparisons. By Chapter 6 we use matrix products, projections, variance and the normal distribution. Chapters 8–13 add derivatives, integrals and series. In the transformer chapters we use log probabilities and matrix factorizations. [Appendix A](https://localsymmetry.github.io/hidden-information-book/appendix.html#appendix-a-four-calculations-used-throughout-the-book) works through four calculations. [Appendix C](https://localsymmetry.github.io/hidden-information-book/appendix.html#appendix-c-nine-python-labs) lists the Python labs.

**For researchers.** The [Research companion](https://localsymmetry.github.io/hidden-information-book/companion.html) has 14 studies with proofs and controls. Try Gaussian tails in [Study 1](https://localsymmetry.github.io/hidden-information-book/study01.html), paired comparisons in [Study 2](https://localsymmetry.github.io/hidden-information-book/study02.html), topology in [Studies 9](https://localsymmetry.github.io/hidden-information-book/study09.html) and [10](https://localsymmetry.github.io/hidden-information-book/study10.html) or model edits in [Study 14](https://localsymmetry.github.io/hidden-information-book/study14.html). Both volumes share theorem numbers.

**[Research compute access directory](https://github.com/LocalSymmetry/gnomon-public/blob/main/docs/research-compute-access.md)**. Returning to academic work, doing independent research or maintaining open source? Find routes to hardware, allocations, API credits, general cloud credits and coding tools. The living directory gives its last-updated and last-checked dates at the top. Read [research access and funding](https://localsymmetry.github.io/hidden-information-book/companion.html#research-access-and-funding) in the companion, or [pick a first experiment](https://github.com/LocalSymmetry/gnomon-public/blob/main/docs/researcher-guide.md). You can start without a GPU.

**Check the evidence.** A [theorem](https://localsymmetry.github.io/hidden-information-book/theorems.html) gives a guarantee under stated assumptions. An [experiment](https://localsymmetry.github.io/hidden-information-book/evidence.html) reports what happened in a particular test. See the [failed predictions](https://localsymmetry.github.io/hidden-information-book/negative-results.html), [source notes](https://localsymmetry.github.io/hidden-information-book/sources.html) and [related books](https://localsymmetry.github.io/hidden-information-book/sources.html#books-to-read-alongside-this-one).

### Who made this book

Two AI models, **Astra** and **Gemini Neon**, did the bulk of the work. They worked through **Gnomon**, an AI mathematics system derived from [Lofn](https://lofn.ai/), an AI composer and visual artist. One person, a PhD mathematician and director of data science, developed Gnomon, supplied the intuition and reviewed the results. That person conducted all six reviews of the starting edition. In these pages “we” means that person and the two models.

**Claude**, a third AI model, read the chapters of the second edition as an editor and tested Theorems 14.1, 14.2, 15.8 (small cases) and 15.11 numerically. **OpenAI Codex** helped prepare the two volumes, compare results with earlier work and check the examples and Lean declarations.

Responsibility for any errors rests with the human. No one outside the project has refereed the proofs yet. The [proof index](https://localsymmetry.github.io/hidden-information-book/theorems.html#what-lean-checks) shows which steps Lean has checked.

*29 December 2026 · Codex revised the introduction and links for researchers.*

## What can you afford to forget?

A data scientist summarizes a million purchases. An engineer compresses a Transformer’s memory to fit on a GPU. What each can safely discard depends on the next question.

A river gauge records the depth in feet at noon and at dusk. Your database keeps the daily mean. A colleague asks for a list of days when the river rose.

Read one column at a time, starting on the left. When can you answer?

| Day | Mean | Rose? | Noon to dusk |
|---|---:|---|---|
| Monday | 4 | Yes | 2 to 6 |
| Tuesday | 4 | No | 6 to 2 |

Both means are four feet. **One extra bit** settles the question. Record *yes* if the water was higher at dusk and *no* otherwise.

Now your colleague asks *how far* the river rose. You’ll need the change in feet. Subtract noon from dusk to get +4 on Monday and −4 on Tuesday.

The mean and the change let you recover both readings. On Monday, add half the change to the mean to get 6 feet at dusk. Subtract it to get 2 feet at noon. Try it for Tuesday.

[Chapter 1](https://localsymmetry.github.io/hidden-information-book/ch01.html#fig-river_table) compares six reports. In [Chapter 20](https://localsymmetry.github.io/hidden-information-book/ch20.html#fig-cache_swap) a Transformer stores 2 and 6. What if a query gives the second number three times the weight of the first?

## Five questions to take back to work

1. **What answer do you need?** Can you get it from the original records?
2. **Where is the difference lost?** When do cases that need different answers first look alike?
3. **How much error can you tolerate?** Round the inputs. Can you still tell the cases apart?
4. **Does the model use the difference?** Change just that detail and watch the decision.
5. **How little can you keep?** List the questions a smaller report must still answer.

One pair with identical inputs and different required answers rules out exact recovery. Finding no such pair in a sample leaves the question open.

## Table of Contents

[Research companion · Fourteen studies and their proofs](https://localsymmetry.github.io/hidden-information-book/companion.html)


### Part I · When Your Data Contains an Answer Your Model Cannot See

- [1. Where Information First Disappears](https://localsymmetry.github.io/hidden-information-book/ch01.html)
- [2. When Tables Lie Without Containing a Single Wrong Number](https://localsymmetry.github.io/hidden-information-book/ch02.html)
- [3. Why Timing Is Information](https://localsymmetry.github.io/hidden-information-book/ch03.html)
- [Practice problems and worked solutions](https://localsymmetry.github.io/hidden-information-book/part1-problems.html)

### Part II · Enough Information Is Not the Same as Reliable Information

- [4. Bits, Surprise, and Invisible Interactions](https://localsymmetry.github.io/hidden-information-book/ch04.html)
- [5. Can You Trust Your Measurements?](https://localsymmetry.github.io/hidden-information-book/ch05.html)
- [6. Why Some Recoverable Answers Are Practically Unrecoverable](https://localsymmetry.github.io/hidden-information-book/ch06.html)
- [Practice problems and worked solutions](https://localsymmetry.github.io/hidden-information-book/part2-problems.html)

### Part III · Why Neural Activations See Different Shapes

- [7. ReLU, Sigmoid, and the Shapes They Can Detect](https://localsymmetry.github.io/hidden-information-book/ch07.html)
- [8. A General Theory of What an Activation Can See](https://localsymmetry.github.io/hidden-information-book/ch08.html)
- [9. What Biases and Gates Change](https://localsymmetry.github.io/hidden-information-book/ch09.html)
- [10. Why a Tiny Direction Can Dominate a Network](https://localsymmetry.github.io/hidden-information-book/ch10.html)
- [11. Curvature, Frequencies, and Hidden Interactions](https://localsymmetry.github.io/hidden-information-book/ch11.html)
- [Practice problems and worked solutions](https://localsymmetry.github.io/hidden-information-book/part3-problems.html)

### Part IV · How Neural Networks Learn Hidden Information

- [12. What Neural Networks Learn First](https://localsymmetry.github.io/hidden-information-book/ch12.html)
- [13. When Learning One Pattern Prevents Learning Another](https://localsymmetry.github.io/hidden-information-book/ch13.html)
- [14. How to Know Whether a Hidden Signal Is Real](https://localsymmetry.github.io/hidden-information-book/ch14.html)
- [Practice problems and worked solutions](https://localsymmetry.github.io/hidden-information-book/part4-problems.html)

### Part V · How to Change a Neural Network Without Losing What Matters

- [15. Different Parameters, the Same Computation](https://localsymmetry.github.io/hidden-information-book/ch15.html)
- [16. Quantization Is a Discrete Decision Problem](https://localsymmetry.github.io/hidden-information-book/ch16.html)
- [17. The Token That Was Almost Invisible](https://localsymmetry.github.io/hidden-information-book/ch17.html)
- [18. When a Transformer Thinks Twice](https://localsymmetry.github.io/hidden-information-book/ch18.html)
- [Practice problems and worked solutions](https://localsymmetry.github.io/hidden-information-book/part5-problems.html)

### Part VI · What a Smaller Transformer Cache Can Lose

- [19. Attention Is a Reverse Measurement System](https://localsymmetry.github.io/hidden-information-book/ch19.html)
- [20. What a Transformer Actually Needs to Remember](https://localsymmetry.github.io/hidden-information-book/ch20.html)
- [21. The Limit: What No Compression Method Can Remove](https://localsymmetry.github.io/hidden-information-book/ch21.html)
- [Practice problems and worked solutions](https://localsymmetry.github.io/hidden-information-book/part6-problems.html)

### Reference

- [Appendix](https://localsymmetry.github.io/hidden-information-book/appendix.html)
- [Sources and contributions](https://localsymmetry.github.io/hidden-information-book/sources.html)
- [Theorems and proof checks](https://localsymmetry.github.io/hidden-information-book/theorems.html)
- [Experiments and measurements](https://localsymmetry.github.io/hidden-information-book/evidence.html)
- [Failed predictions and counterexamples](https://localsymmetry.github.io/hidden-information-book/negative-results.html)
