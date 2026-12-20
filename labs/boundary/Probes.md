# What does the signal carry?

[Try two experiments](https://localsymmetry.github.io/hidden-information-book/labs/probes.html) · [Chapter 14](https://localsymmetry.github.io/hidden-information-book/ch14.html#what-does-the-signal-carry) · [Proofs and limits](Switchboard.md) · [Run the checks](check_probes.py)

A probe can be an experiment. Before looking at the next answer, write down what two competing explanations predict. Pick the cheapest intervention on which they disagree. If none is available, specify the missing access. In this guide a *cut* is the list of states we may inspect or replace at a specified time, and a *world* fixes the facts, their surface form and all associated donors. Run the later questions independently from copies of the same state.

**Status.** These are research designs and constructed controls. The checks run on ordinary Python 3.10 or later with `python check_probes.py`. They do not evaluate a language model. [Our earlier two-box measurements](https://localsymmetry.github.io/hidden-information-book/labs/two-boxes.html) illustrate a real failure when donors change. [Follow-up experiment](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/community) compares neuron groups on Qwen3-4B. The original seven Llama neurons remain a separate test.

## Twelve probes in recommended order

| # | What could be mistaken for what? | Experiment | Failure to look for |
|---:|---|---|---|
| 1 | Answer, address, table or enabling signal | Cross the table and requested key. Transplant the candidate in an intact network. Then disable and restore it with correct and incorrect donors. | Every donor restores copying equally well. This supports generic enabling over transfer of a particular identity. |
| 2 | A stored fact or a prepared answer | Make one edit at the prefix cut. Only then reveal a question, its inverse, a comparison or a protected query. Compare with a natural rerun for each. | Improving one contrast while another continuation contradicts the edit. |
| 3 | Ordinary route or dormant branch | Test two indistinguishable circuits. Allow the analyst to ask for one extra internal intervention. | Naming a unique route from identical evidence, or refusing to distinguish the circuits after the decisive intervention. |
| 4 | Reusable symbol or convention between partners | Train a ring and an exposure-matched pairing. Change partners without changing the marginal symbols. | A label reads out well but fails systematically on an unseen composition. |
| 5 | One semantic variable or one physical location | Shear the code, then edit the common cell alone and with compensating writes. Vary the number of readers. | The mean signed error is zero while both signs are individually wrong. |
| 6 | Discarded signal or cancellation between paths | Untie two copies of one source at a declared cut. Cross the copy assignments in both orders. | All tied interventions agree. The crossed effects reverse sign. This diagnoses an extension off the natural diagonal. |
| 7 | Joint computation or two main effects | Measure $I=f_{11}-f_{10}-f_{01}+f_{00}$ on four actual inputs and on the corresponding joint and single edits. Lock a scalar logit contrast first. | A patch gets both main effects right and the interaction wrong. Compare additive, product and redundant controls. |
| 8 | No use or spare copies | Search small coalitions for minimal successful swaps and minimal disruptive deletions. Repeat with one route already disabled. | Three copies with a majority reader ignore every singleton replacement. Each pair is decisive. Report boundary cases and search cost. |
| 9 | Broad feature or collection of exceptions | Cross parent class and subtype independently. Change the parent, preserve the subtype index and recompute the joint label. Hold out entire subtypes. | Apparent absence of the parent on one subtype. Compare a single latent with a group, preserving the original reconstruction residual. |
| 10 | Inaccessible information or a poor coordinate system | Encode a sign $v$ as $(r,rv)$ with independent fair signs. Compare a linear reader, a product reader and swaps matched on $r$. | Each unit alone is independent of $v$ yet the product recovers it exactly. Demand transfer at fixed mask, plus an unmatched-mask control. |
| 11 | Shared channel or context-specific channels | Cross source and receiver contexts. Estimate response blocks along calibrated source directions. Inspect rank, shared rows and path gains. | Two response matrices can have identical diagonal entries and different rank. Severe cancellation can hide an incompatible wiring behind small error. |
| 12 | Erasure, a moved signal or a changed reader after tuning | On matched base and tuned checkpoints cross original and refitted probes, direct swaps and aligned swaps. Test neutral completions and changed instructions. | A frozen probe fails but refitting succeeds, or decoding survives while ordinary reliance drops. Without support and alignment controls the mechanism is unresolved. |

Begin with 1–3 to test an explanation. Use 4 to design a training task. Use 5–11 to diagnose a failure. Reserve 12 for checkpoints with a compatible tokenizer and an explicit alignment model.

## First target on a real model

Shilov, Fel, Haklay, Bushnaq and Lewis found an in-context copying community in Llama-3.1-8B. [Figure 12 and Appendix F](https://static.goodfire.ai/neuron-communities/neuron-communities-paper.pdf#page=24) identify L23:6134, L23:9338, L24:6644, L25:5948, L25:8114, L25:12040 and L27:7545. Removing L23:6134 changed mean KL from 0.05 to 7.37 in a subset study retaining the community and the always-on neurons within the tested layers. The sample consisted of 100 prompts already passing the community criteria. Reproduce the authors' layer and neuron indexing from their [implementation](https://github.com/goodfire-ai/neuron-communities) before hooking the model.

### Experiment 1. Move a key without moving its answer

Construct four inputs by crossing two tables and two keys. Use one-token labels verified in context. Balance answer frequency, length and requested position. Vary role labels independently of table order.

| Table | Ask A | Ask B |
|---|---|---|
| Recipient | red | blue |
| Donor | gold | green |

Start in the red cell. Transplant from the green cell. Compare the resulting next-token distribution to **four** clean model distributions. Predict blue for a transplanted address, gold for a transplanted table with the original question, green for a transplanted selected answer. Red is consistent with no change. An already selected slot could imitate a whole table on this test. Probe 2 asks what else changes.

1. Run all directions and retain every sampled world. Record mathematical answers and the model's natural outputs separately. Report the fraction with separated references, the fraction the model solves and all overlaps. Never let successful patches select the evaluation examples.
2. At the final prompt position transplant the post-activation MLP coordinates before their output projection. Test L23:6134 alone, all seven together and the other six. Use saved donor values at each hook and let other computations run. Later writes can override earlier ones. Report separate single-layer and joint effects. Repeat with independently nominated earlier attention outputs, separately and jointly. Predict the interaction sign before comparing groups.
3. Delete or resample the candidate and try rescue with correct, unrelated, same-answer and wrong-answer content. A rescue with a wrong donor may restore a general enabling condition. Natural baseline saturation and inactive sites also produce nulls. Retain a separate mixed or unresolved category.
4. For a predeclared tolerance $\eta$, call one reference distinguishable from another only if their TV distance exceeds $2\eta$. A response within $\eta$ of one such reference cannot be within $\eta$ of the other. Require exactly one fit and separation from every rival to assign a role in that world. Include all unassigned worlds in coverage. Repeat on unseen families and distractor lengths.

### Experiment 2. Change the fact before the question exists

At a cache cut before the requested key, commit a write intended to change A from red to gold. The donor changes B as well. Run separate suffixes asking for A, for B, for a relation that depends on both, and for an untouched fact. Their targets come from a natural input with A gold and B blue. Prevent the donor or search procedure from reading future query tokens. Keep the old and full-donor reruns as rivals. Use identical positions or document the alignment. A final-position intervention from Experiment 1 cannot serve as this prefix write.

For world $i$, write $p_{iq}$ for the clean counterfactual distribution and $r_{iq}$ for the edited one. Use full-vocabulary next-token probabilities at a fixed scoring position. Report separately the largest TV for changing queries and the largest TV for protected queries. The primary loss is

$$
d_i=\max_q \left(\tfrac12\sum_y |p_{iq}(y)-r_{iq}(y)|\right).
$$

Show exact top-choice matches, ties, correct arithmetic and contrast improvements in separate columns. If only the top $k$ tokens and their original probabilities survive, the omitted tail is unknown. For lists $P,Q$, let $\bar q_y$ equal the observed $q_y$ or, if absent, the smaller of residual mass and the last listed probability. With $L(P,Q)=\sum_{y\in P}(p_y-\bar q_y)_+$,

$$
\max(L(P,Q),L(Q,P))\le \mathrm{TV}(p,q)\le 1-\sum_{y\in P\cap Q}\min(p_y,q_y).
$$

The positive excess on a subset lower-bounds total variation. The observed overlap lower-bounds total overlap. Allow for numerical rounding. If a threshold lies inside the interval, record uncertainty. A softmax over the displayed tokens alone changes the question.

### Experiment 3. Make a method earn a route claim

Use the exact twin construction in [Switchboard.md](Switchboard.md). Randomize internal names and which graph is served. Under cut-only access require an answer identifying the equivalence class or abstaining from a unique route. After allowing the specified clamp require correct identification. Also include a graph where just the second question breaks the tie, and ordinary positive controls. A method that always abstains fails this second test.

## What would count as a win?

Freeze model hashes, prompt generators, candidate budgets, nulls, tolerances, tie policy, endpoints and split seeds before testing. The following numbers are a proposed design. They are not measured advantages.

- **Replicate the comparator first.** In the original Goodfire task keep the final-position convention, attribution screen, retained hubs, layer sets, six-resolution union and 128-neuron cap. The two clean-to-ablated KL necessity thresholds are at least 0.7 nats and within-layer sufficiency at most 0.2. Their 10.3% coverage concerns at least one layer on their distribution. A copying-task pass rate has a different denominator.
- **Use strong rivals.** Include the published group, matched random groups, the whole residual as an upper-resource diagnostic, linear and low-rank nonlinear readers with specified edits, supervised DAS, MDAS and grouped sparse autoencoder edits with the original residual preserved. Include a forked-futures method with identical operations and access. Distinguish methods supplied with labels from unsupervised ones. Match compute, labels, search size, cut, norm and write support or show separate resource curves. Count free intervention dimensions and physical writes separately.
- **Guard against leakage.** Split by template family, semantic world and donor pool together. Refit the whole search under within-stratum random labels and wrong-site interventions. Use same-value and wrong-value donors, rotated coordinates where the architecture permits them, and an optimized decoy. Report support failures when matched donors do not exist. A perfect proxy supplies no independent variation.
- **Predeclare a decision.** For example require a reduction of more than 0.05 in mean worst-query TV against every matched primary rival, with protected-query deterioration under 0.01, on two untouched suites. Use paired uncertainty on independent families. Resample the outermost independent unit with all forks, edits and donors kept together. If one template or donor pool is shared across worlds, those worlds are not independent replicates.
- **Control false wins.** For $B$ prespecified one-sided comparisons and $m$ independent equally weighted clusters, a conservative simultaneous lower bound for an improvement in $[-1,1]$ is $\bar D-\sqrt{2\log(B/0.05)/m}$ by Hoeffding and a union bound. Reverse the sign for a harm limit. Plan sample size before collecting data. A wide bound means inconclusive. Report identification coverage and conditional errors together, with a separate cap on false route claims from the blinded tests. Repeated seeds on one model do not establish transfer to another model.

## Where these tests come from

[Bricken et al.](https://transformer-circuits.pub/2023/monosemantic-features/index.html) develop dictionary features. [Chanin et al.](https://arxiv.org/abs/2409.14507) analyze absorption and [Karvonen et al.](https://arxiv.org/abs/2503.09532) benchmark sparse autoencoders. [Geiger et al.](https://proceedings.mlr.press/v236/geiger24a.html) develop distributed alignment search. [Huang et al.](https://aclanthology.org/2024.acl-long.470/) measure targeted changes and isolation. [Mueller et al.](https://proceedings.mlr.press/v267/mueller25a.html) supply an important supervised benchmark. [Ma et al.](https://arxiv.org/abs/2607.27617) already test interfaces across forked futures. [Makelov et al.](https://arxiv.org/abs/2311.17030) and [Liu and Chen](https://arxiv.org/abs/2609.39243) motivate the route controls. [Zhang and Nanda](https://arxiv.org/abs/2309.16042) study how patching choices affect conclusions. The finite constructions here are our derivations. Priority is open.
