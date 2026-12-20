# What can deletion tell us about a transplant?

Imagine that you can watch every probability as you silence a group one member at a time, in every order. Can you predict what happens when you replace this group with the values it took on another prompt?

## A two-coordinate example

The recipient retains a context bit $x\in\{-1,1\}$. Two units both take the value $x$. Write $s=(h_1+h_2)/2$. Consider two readers whose three logits are $(6z,0,-6z)$.

| Reader | Rule for $z$ | Clean | Both units deleted | Write both values from $-x$ |
|---|---|---|---|---|
| Copies the sign | $s$ | $x$ | 0 | $-x$ |
| Reads the magnitude and uses the context sign | $x\lvert s\rvert$ | $x$ | 0 | $x$ |

For any two attenuation factors $a,b\in[0,1]$, the state is $(h_1,h_2)=(ax,bx)$. Hence $s=x(a+b)/2=x\lvert s\rvert$. Both readers give the **same distribution for every attenuation**, including all four binary masks. They agree locally around each clean point as functions of the two units, so the clean gradients there agree too.

With both units removed, each reader gives a uniform distribution. Relative to the clean prediction this costs about 1.081 nats of KL. With both retained the cost is zero. Give the layer any number of irrelevant additional units and take the fixed group to be the first two, with no background units reserved. The local removal, keep-only and empty-layer tests then pass the 0.7, 0.2, 0.7 thresholds in both systems. The answers after the swap are opposite. The example concerns a named group's causal tests. It makes no claim that a discovery algorithm would select these two units or classify them as non-hubs.

The difference has an exact location. Attenuation can drive the signal to zero. It cannot cross zero here. A donor from the other context crosses it. The context is a genuine second path to the output. Removing that path would change the question.

## When is the answer to a new intervention determined?

**Finite reader test.** Fix the upstream network. Let $S$ be the finite set of **complete** input states at a downstream reader for which its full output logits have been observed. Include every residual or side input the reader can use. Assume the class of possible readers allows adding arbitrary finite ReLU networks to the logits. Given only these observations, the logits at a test state $v$ are identified exactly when $v\in S$. The same conclusion holds if we also know every existing derivative at those observed states.

**Proof.** An observed input already has its answer. For a missing input, choose $0<r<\min_{u\in S}\lVert u-v\rVert_1$ (any positive radius for empty $S$). Add the following function to a compatible reader's logits, with any vector $w$.

$$
w\max\{0,1-\lVert u-v\rVert_1/r\}.
$$

Each absolute value is a sum of two rectified linear units. This function vanishes on a neighborhood of every observed state and equals $w$ at the test state. Choosing $w$ freely sets any requested test logits while preserving all observations. This proves the assertion. It also lets us set any strictly positive test distribution if only probabilities are observed.

**Scope.** The negative direction applies even with full finite observations. A passing threshold alone reveals less. The positive direction requires observing the actual outputs. The proof allows the downstream function to vary and holds a single observation boundary fixed. A known reader, a restricted architecture, an accepted regularity bound, or an actual run at the missing state provides additional information. The argument does not say a particular fixed transformer could implement every modified reader. The explicit sign example above is stronger in one respect, since the agreement covers a continuum of masks.

## Use in the lab

Write down the clean recipient, the set of states the planned masks can reach and the state created by an actual donor. Ask which path still carries the recipient's context. If the donor state has never been tested, use the same coordinates and test it. Include a donor that should keep the answer, and, for a multi-layer group, distinguish keeping the later neurons live from resetting them to their clean values.

The construction applies a standard local interpolation argument to this comparison. The experimental distinction draws on [interchange interventions in causal abstraction](https://proceedings.neurips.cc/paper_files/paper/2021/file/4f5c422f4d49a5a807eda27434231040-Paper.pdf) and [Shilov et al.'s community ablations](https://static.goodfire.ai/neuron-communities/neuron-communities-paper.pdf). We make no priority claim for the general interpolation argument. Run [separation.py](separation.py) to check both signs, 25 attenuation choices per sign and a finite example of the added function. The algebra above covers all attenuation factors.
