# Decoder messages • Chapter 14

Can a model carry the answer to step one into step two? The experiment separates what a native decoder uses from what a new reader can do with its early representations. Theorem 14.3 applies to the explicit reader for each fixed pair of tables. The native transformer retains many other paths.

## Result

The strongest evidence is the intervention on the learned head. Across 64 matched families, replacing the intermediate distribution with the opposite world's distribution yielded the intended crossed answer in 256/256 cases. Swapping two of the head's contextual keys redirected 256/256 predictions to a specified alternative. Swapping two irrelevant keys preserved 256/256. The softmax transposition identity predicted the entire change to within 4 × 10⁻¹⁶ in double-precision arithmetic on stored attention weights. The values in these tests are visible letters. The keys are contextual vectors. No edits to Qwen weights were made.

| Controlled evaluation | Correct | Difference from routed head |
|---|---:|---:|
| Native direct completion | 41/256 | 84.0 pp |
| Native two-step completion | 59/256 | 77.0 pp |
| Equal-sized learned reader with both tables pooled | 91/256 | 64.5 pp |
| Chat, single question, follow-up | 39/256 | 84.8 pp |
| Chat, two separate lookups, follow-up | 177/256 | 30.9 pp |
| Scheduled attention, hard intermediate | 256/256 | 0 pp |
| Scheduled attention, soft intermediate | 256/256 | 0 pp |
| Exact table evaluation | 256/256 | 0 pp |

The routed head's paired advantage over the same-context two-step completion was 77.0 points (family bootstrap 95% interval 71.5–82.4). The separate-chat follow-up advantage was 30.9 points (23.4–38.7). The intervals condition on the chosen tasks, prompts and trained weights. Quantify training uncertainty with additional fits before drawing a population conclusion. The perfect score is a sample observation.

**Main comparison.** The planned improvement threshold and explicit transfer threshold passed. The native residual gate failed. Block 30 had the highest discovery transfer, 20/128. On test it gave 40 intended crossed outputs, 37 donor copies, 37 unchanged correct destinations, 36 other-corner destinations and 106 outside the quartet. Only 2 directions had both original prompts correct and stable under cached replay. The ridge probes across the five sampled cuts scored 9.8–12.5% on recovering the first destination. A failed linear readout leaves more general codes possible. The final token may not be the right site.

**Numerical controls.** Cached last-token replay at the selected cut changed 6/256 unpatched choices. The stable subset gave 37/250 crossed answers. The follow-up replaced the vector inside an ordinary full forward of the same shape. Identity was bit-exact on the scored logits, with 40/256 crossed and only six directions in which both original prompts had the correct answer. The full and cached native baselines differed on 11 choices. The chat-formatted intervention produced 39/256 desired answers, exactly the same count as donor copies. None of this supports a general absence of internal reasoning.

**Transfer.** Independent four-map tasks gave 64/64 for the scheduled head versus 8/64 for both native completions. Replacing the arrow with “maps to” gave 64/64 on sampled starts but 509/512 over all starts. We found no benefit from preserving soft uncertainty over taking a hard intermediate on the primary test. A cyclic one-letter error between steps destroyed all 256 correct outcomes. Compressing eight messages into four by pairing adjacent symbols gave 1,024/2,048 correct. Under the specified fixed-context protocol this attains the finite-message average ceiling. Reversing the table order and row-normalizing the transposes gave 2,048/2,048 correct inverse queries. A normalized transpose is not a general Bayesian inverse under arbitrary priors.

## Which change mattered?

An indicator at every occurrence of a letter is a pointer value. Each row of a table contains the source and destination. Since each label appears exactly twice, a reader using only token embeddings and no context or position would see the same multiset for every table. Its predictions could not depend on the permutation. The trained query finds the output position using context already present in the frozen block. The correct first output slot had the highest attention weight in all 256 cases, with a minimum weight of 0.9813.

The pooled control removes the span schedule and repeats one shared transition. It has the same 20,480 query weights, supervision, optimizer and initialization. Pooling structurally restricts it. The native methods have no task training. A comparison against an equally supervised full transformer with matched compute remains outstanding.

## Direction stress test

Swapping the order in which the source and destination appear exposed a real failure. The head trained on arrows went from 62/64 on active sentences to 7/64 on reversed sentences about the same events. Supplying the orientation and transposing each transition recovered 56/64.

We then froze a four-way choice of reading each transition forward or transposed and row-normalized. For each episode we chose the direction pair by the joint likelihood of the supplied final answers on three demonstration problems. There were no intermediate labels or gradient updates. The fourth problem used completely new tables and start sampled independently. The episode's wording convention applied to all four examples. The four orientations were balanced.

| Wording family | Fixed forward | One demonstration | Three demonstrations | Given orientation |
|---|---:|---:|---:|---:|
| handed / received | 47/128 | 90/128 | 117/128 | 120/128 |
| sent / got | 49/128 | 91/128 | 116/128 | 120/128 |

The three-example selector recovered the true direction pair in 124/128 episodes in each family. The paired gains over fixed forward were 54.7 points (47.7–60.9) and 52.3 points (44.5–59.4), using a stratified episode bootstrap. One-example and three-example results include the cost of extra examples. The first family passed the repair thresholds. These additional tasks were designed after observing the original failure. The method assumes a stable convention across an episode. It still needs the schema and a known candidate library.

## Reproduction

Tested on one NVIDIA RTX 3060 with 12 GiB, Python 3.12, PyTorch 2.11.0+cu128, transformers 4.57.6 and NumPy 2.4.6. Use a compatible CUDA PyTorch and local [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) snapshot. In a fresh copy of this directory set the environment variable `QWEN_DIR` to that snapshot. No automatic downloads. No remote model code. Different hardware may change close logits. Use a fresh directory per run because the scripts cache frozen representations. All scores are restricted to eight answer tokens, with leading spaces for raw completion and bare letters for chat.

Run these commands in order. The rational checker also runs alone without a model via `python message_bound.py`.

```sh
python run.py
python score.py
python message_bound.py test.npz
python export.py
python run.py --follow
python extra_score.py
python run.py --direction
python direction_score.py
```

The main fit uses one seed, 1,200 AdamW steps with batch size 32, learning rate 0.12 and weight decay 0.002. The eight queries start at Gaussian scale 0.05. Contextual keys have unit Euclidean norm. The label is the result of two lookups for each of eight starting letters. Every head prediction for a table pair is computed from the same two matrices. The sampling unit is a quartet, including for the crossed interventions. The direction stage uses only the first eight blocks and batches of 16. A duplication check against the original batch size gave no changed top-one table rows in 16 repeated examples, with a maximum probability difference of 0.0232 or less.

See [results.json](results.json) for counts and intervals. [Study notes](plans.md) distinguish the initial design and subsequent checks. These local notes were assembled for publication after the runs. They are not an externally time-stamped preregistration. The counts concern generated problems. They are not evidence of an improvement in general language quality, speed or model size. For fully parsed tables an exact lookup is simpler.
