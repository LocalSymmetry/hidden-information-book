# Hidden Information
## What Data, Neural Networks, and Transformers Can and Cannot See

*LocalSymmetry · Gnomon Research Series · Second edition*

## Preface

A river gauge reports an average depth of four feet for the day. It took one reading at noon and one at dusk. Did the water rise between the two readings?

| Day | Noon | Dusk | Mean |
|---|---:|---:|---:|
| Monday | 2 | 6 | 4 |
| Tuesday | 6 | 2 | 4 |

On Monday the water rose four feet between readings. On Tuesday it fell four feet. The gauge gave the right average both days. What would you ask it to keep?

Suppose we can afford one more number. If we care only about the direction of change, its sign will do. If we want to reconstruct both readings, keep the difference, dusk minus noon. The mean plus half the difference gives the depth at dusk. Subtract half the difference to get the depth at noon.

Now suppose the gauge reports a second average that gives the later reading three times as much weight as the earlier one. On Monday it reports $(2+3\cdot6)/4=5$. On Tuesday it reports $(6+3\cdot2)/4=3$. Can you recover the change from the two averages?

The second average minus the first equals one quarter of the change. Multiply the gap by four. That factor of four also multiplies any error in the gap. If the gauge gave the later reading only a little more weight, the arithmetic would be less forgiving still.

**What can we recover, and how accurately?** A reader is a rule that turns the available measurements into an answer. Much of this book starts with two cases like Monday and Tuesday. Make them agree on everything a reader can see. Then find a question on which they disagree.

In [Chapter 1](https://localsymmetry.github.io/hidden-information-book/ch01.html), a bank knows how much a customer spent but has lost track of where the money went. In [Chapter 8](https://localsymmetry.github.io/hidden-information-book/ch08.html#fig-activation_atlas), the reader is a single ReLU neuron with no bias. Two triangles can give it the same answer at every angle. Change the activation or add a layer and try again. By [Chapter 20](https://localsymmetry.github.io/hidden-information-book/ch20.html#fig-cache_swap) the river readings reappear as two values in a Transformer’s memory. The model must decide what to keep before it knows which average someone will ask for.

## Four Reading Tracks

| Start with a question | Chapters to read |
|---|---|
| Which part of a data pipeline lost the answer? | 1–3, then 4–6 for errors and noise |
| Can a network see the pattern, and will it learn it? | 7–14, with 4 and 6 for background |
| Which changes to a model preserve its decisions? | 15–18, with 10 and 14 for background |
| What can we leave out of a Transformer’s memory? | 19–21, with 1, 6 and 15 for background |

## How to use this book

Read the opening example with a pencil. Before you move a slider or uncover a solution, predict which quantity will change and which will stay fixed. If a table says that a distinction is invisible, choose a measurement allowed by that row and try to separate the two cases. One successful measurement is a counterexample.

The main calculations use matrix multiplication, derivatives, expectations and conditional probabilities. The [illustrated glossary](https://localsymmetry.github.io/hidden-information-book/glossary.html) has a short example for each term. The longer proofs can wait until you need them. Each of the six parts ends with four problems and worked solutions. The [appendix](https://localsymmetry.github.io/hidden-information-book/appendix.html) collects notation and the nine Python labs.

A chapter can contain a theorem, a numerical check and a result from a trained model. The labels at the top tell you which kinds of evidence appear. The [source notes](https://localsymmetry.github.io/hidden-information-book/sources.html) trace the arguments. The [theorem index](https://localsymmetry.github.io/hidden-information-book/theorems.html) identifies the steps checked in Lean. Read the [experiments](https://localsymmetry.github.io/hidden-information-book/evidence.html) alongside the [failed predictions](https://localsymmetry.github.io/hidden-information-book/negative-results.html). In Chapter 17, the same model edit improves average predictions and costs the model correct answers on a multiple-choice test.

## Table of Contents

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

### Part VI · Why Transformer KV Caches Can Be Much Smaller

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
