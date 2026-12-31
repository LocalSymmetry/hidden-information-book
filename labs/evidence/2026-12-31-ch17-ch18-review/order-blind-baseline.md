# Chapter 18: an order-blind baseline

**Review addendum, 31 December 2026.** Companion to [the recovered results](README.md). This is a CPU-only reconstruction of the input generator, not a rerun of either model or a recovery of its predictions.

## The observation

The five initial register values are distinct. Represent the displayed swaps by an undirected graph: the vertices are registers and each swap supplies an edge. A digit can move only inside its connected component. Let `C(q)` be the component containing the queried register `q`.

The evaluation generator guarantees that the queried register's final value differs from its initial value. Therefore the correct digit belongs to the set of `|C(q)| − 1` distinct initial values of the other registers in `C(q)`. Uniform guessing over this set has conditional probability `1/(|C(q)| − 1)`, irrespective of the order of swaps. This is at least 25% (there are five registers), and is higher when the component has fewer than five vertices. It is a lower bound on the best available order-blind strategy, not a ceiling.

## Reconstructed inputs

The original runner `run_stage2_v2_s5_swaps.py` (SHA-256 `2286832a939b3fe0576214cd01f3cb0c9c3cc8ce33613a3165f03a7bd5ac79a5`) was parsed to execute **only** its register constants, StateProblem record, generate_state_problem and build_benchmark_splits. No model imports were executed. Python 3.14.3, original seed 20261219, n_train=512, n_eval=256, and archived calibrated base_hops=5. All 768 generated evaluation items had five distinct initial values and changed targets. Forward simulation and reverse tracing agreed with the generator's key on every item. The split sizes and swap depths match the original configuration. The original run did not retain an input manifest or per-row predictions, so this is a deterministic regeneration using the preserved generator and parameters, not a byte-for-byte comparison to a historical manifest.

| Split | n | 1 candidate | 2 candidates | 3 candidates | 4 candidates | Expected correct | Expected accuracy | Recorded G3 T4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ID (5 swaps) | 256 | 2 | 10 | 64 | 180 | 220/3 | 28.6458% | 54/256 (21.0938%) |
| ShiftDepth (7 swaps) | 256 | 0 | 2 | 23 | 231 | 797/12 | 25.9440% | 60/256 (23.4375%) |
| ShiftFmt (5 swaps) | 256 | 1 | 8 | 72 | 175 | 291/4 | 28.4180% | 54/256 (21.0938%) |

For candidate-set size counts `h₁, h₂, h₃, h₄`, the expected number correct is exactly `h₁ + h₂/2 + h₃/3 + h₄/4`. These are expectations of an explicitly defined randomized baseline on the regenerated inputs, not measured model accuracies or new significance tests. The previous one-sided paired tests still compare G3 with B3. The baseline strengthens the reason not to interpret that comparison as evidence of learned swap composition.

## A discriminating example

Start with registers 0, 1, 2, 3, 4 containing A, B, C, D, E. Query register 0.

1. Swap (0,1), then (1,2): register 0 contains B.
2. Swap (1,2), then (0,1): register 0 contains C.

Both answers differ from A; both cases have identical visible unordered edges and initial values. A deterministic strategy that ignores order must miss at least one of these two cases. To extend to five swaps **without an immediate repeated unordered edge**, append the same three swaps (2,3), (3,4), (2,3) to both: these do not touch register 0, nor immediately repeat either prior last edge. The answers remain B and C. The graph-superset bound still holds even though this extension joins all five registers.

An exact functional checker follows the queried register backwards through the swaps. Whenever the backward trace is one of the two endpoints, replace it with the other endpoint; otherwise leave it alone. Read the initial digit at the terminal traced register. The example or a larger held-out matched family can test both views jointly, isolating knowledge that requires order. It is not part of the historical model evaluation.

No new model runs, changes to the published chapter text, or spending were made for this addendum.
