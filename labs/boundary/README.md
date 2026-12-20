# A fact and its consequences

**An open experiment and four mathematical notes.** Start with [the two-box experiment](https://localsymmetry.github.io/hidden-information-book/labs/two-boxes.html). Every displayed answer comes from a recorded run. A person with a browser can inspect a failure. A person with standard Python can check every count and the exact small proofs. Only new model runs require the weights and a GPU.

## A first reading

1. [Chapter 14](https://localsymmetry.github.io/hidden-information-book/ch14.html#can-we-change-one-fact) asks why recovering two facts can still leave their comparison wrong.
2. [Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#which-facts-can-we-move-separately) derives the minimum error dimension for fixed linear edits.
3. [What has to stay together?](Structure.md) develops structural decompositions, a local tree algorithm, a stability bound and compatible edits. [Which determinant answers the question?](Computations.md) covers spectra, computational shortcuts, cycle obstructions and stochastic transfer. [Three, four or five channels?](Arithmetic.md) is an integer width theorem.
4. [The gap analysis](Gaps.md) separates established work, deductions in these notes, counterexamples and the proposed next 90 days. No priority claim or universal neural classification is intended.

## Recheck without a GPU

Download this folder or the repository. In this directory run these commands with Python 3.10 or later. The score scripts overwrite the derived summaries. The recorded logits are inputs.

```sh
python box_score.py
python cube_score.py
python failure.py
python render.py
python boundary.py
python tree_blocks.py
```

The first two scripts recompute the baseline and the selected edits. The third tests every mask on the conflicting grid. The fourth independently verifies the complete three-choice rule and writes a copy of the lab. Its links and shared styles use the layout of the book website. Running `python scripts/build_site.py` at the repository root puts it in `docs/labs/` with the other recorded lab. The last two scripts check rational projections, arithmetic examples and orthogonal block counts on trees. They need no Python packages.

## What was measured

Each example is a two-line prefix, then one question. See [boxes.json](boxes.json) for exact instructions, tokenizer framing, snapshot, scores and order. Each question starts from a separately constructed copy of the edited prefix cache. A site edit replaces all keys and values there across every layer. The question is always evaluated afresh. The prefix always stops at the last letter, excluding later template tokens. Attention is causal. Copying that final position is a control when everything earlier is identical. We compute scores with selected BF16 unembedding rows promoted to FP32. Conditional probabilities apply softmax only over the specified alternatives. The calculations give no free-generation success estimate.

A pattern of seven bits selects which sites come from the donor, in textual order starting at the least significant bit. Mask 3 takes the first letter and the newline. Mask 66 takes the newline and the final letter. In the JSON, pairs are in lexicographic order AA through DD. Order zero shows box 1 first. Order one shows box 2 first. A shift increments the first displayed letter modulo four. The field called other increments the second displayed donor letter. Questions always follow numerical box order and then equality. Answer indices are zero-based. Yes has index zero.

| File | What to inspect |
|---|---|
| [boxes.json](boxes.json) and [box_results.json](box_results.json) | 32 clean pairs and 192 one-position edits. Clean accuracy 96/96. The first position recovered the new first letter 0/96, falsifying the initial prediction. Last-position replay on the second letter agreed on all three tasks, with zero measured conditional discrepancy. |
| [cube.json](cube.json) and [discovery.json](discovery.json) | All 128 subsets on 16 matched pairs with shift one and order zero. Mask 3 transferred the first letter 16/16. A proper subset recovered all three answers everywhere. Exactly 32 masks passed both full-choice and 0.02 maximum conditional TV tests. Mask 66 is the unique inclusion-minimal passing subset. |
| [confirm.json](confirm.json) and [confirmation.json](confirmation.json) | The remaining 80 matched edits and 288 edits with a conflicting second letter. Mask 66 recovered all three answers 80/80, then 0/288. The worst matched TV was 0.01730. Mask 3 recovered the new first letter 288/288 and all three answers 144/288 on conflicting donors, meeting its lower retrieval threshold and failing universal transfer as predicted. |
| [obstruction.json](obstruction.json) and [obstruction_summary.json](obstruction_summary.json) | All subsets with both letters shifted by one, order zero. Eight pairs lack any correct subset. For AA with donor BB, 32 masks produce the letters B,A and every mask answers Yes. The smallest conditional Yes probability there exceeds 0.9999999999. |
| [plans.md](plans.md) | Sequential predictions and controls written locally. Later stages build on earlier results. This collected file was assembled for publication and is not an external preregistration. |

The 128-site-subset runs reuse the same 16 prefixes for each mask, with three masks per batch except at the end. The two grids collectively have 4,096 prompt, donor and mask combinations. They supply 12,288 top choices. They overlap other tests and are not independent draws. Counts concern a fixed finite set. The 80 confirmation edits use unseen order and shift combinations with the same alphabet and templates. The stronger test changes the other fact in the donor. The secondary additive score in the baseline file is the best scalar uniform additive error on a four-by-four grid. It uses first-choice probability and the first-vs-second log odds. To see the cycle formula, encode the two-sided approximation inequalities as difference constraints on row potentials and negated column potentials. Feasibility is equivalent to the absence of a negative cycle, and simple cycles suffice. Compare [Diliberto and Straus](https://msp.org/pjm/1951/1-2/pjm-v1-n2-p04-p.pdf).

The observed choice rule is specific to these two grids. We did not run every mask for every donor. In particular mask 3 changed the protected answer in four of the 80 matched confirmation cases. Never extrapolate the exact seven-switch rule to all prompts. The rule cannot locate an individual neuron or exclude explanations involving distributed information or nonlinear processing.

## Fresh model run

Use a fresh copy containing the Python files and lab-base.html, with no output JSON files. Point the environment variable QWEN_DIR to the local [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) snapshot identified in boxes.json. Tested with Python 3.12.14, torch 2.11.0+cu128, transformers 4.57.6 and one RTX 3060. The scripts use CUDA, local files and no downloads. Numerical kernels may differ between installations. Review the selection file before the last command if the discovery scores change.

```sh
python boxes.py
python box_score.py
python cube.py
python cube_score.py
python cube.py --confirm
python cube_score.py
python failure.py
python render.py
```

The renderer deliberately asserts the reported top-choice rule and will stop on a counterexample. Inspect the raw output and earlier score reports if that happens. An earlier discovery file ended with a literal backslash and n. The published JSON uses a newline instead. No score was edited.

## Prior work

[Bojie Li](https://arxiv.org/abs/2606.17107) reports failure of field-only KV editing and retention of conclusions at later positions. [Loos and Eberle](https://arxiv.org/abs/2610.41480) study KV-cache patching for fine-tuned behavior. [Geiger et al.](https://proceedings.mlr.press/v236/geiger24a.html) study distributed alignment, [Makelov et al.](https://arxiv.org/abs/2311.17030) warn about misleading interventions and [Zhang and Nanda](https://arxiv.org/abs/2309.16042) examine corruption and metric sensitivity. See the [Qwen3 technical report](https://arxiv.org/abs/2505.09388) for the backbone. The exhaustive two-box switch tables, adversarial donors and fitted choice description are Gnomon experiments.
