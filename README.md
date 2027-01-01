# Hidden Information

*What Data, Neural Networks, and Transformers Can and Cannot See*

LocalSymmetry · Gnomon Research Series · Second edition

Two sets of transactions have the same total. Two triangles give the same answer to every neuron of a certain kind. Two memories agree on the query we just asked. What would it take to tell them apart?

[Practitioner book](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md) · [Research companion](book/RESEARCH_COMPANION.md) · [Open the published site](https://localsymmetry.github.io/hidden-information-book/) · [Browse the labs](labs/README.md)

Use the [four reading tracks](book/00_PREFACE_AND_TOC.md#four-reading-tracks) to find a check for your own work. The [river gauge](book/00_PREFACE_AND_TOC.md#what-can-you-afford-to-forget) shows how one extra bit changes what you can answer.

## What survives? A reconstruction atlas

[Open the atlas](https://localsymmetry.github.io/hidden-information-book/labs/reconstruction-atlas.html) · [Guide for researchers and agents](https://localsymmetry.github.io/hidden-information-book/companion.html#reconstruction-atlas) · [Save the self-contained HTML](labs/atlas/index.html)

Two worlds agree on every pairwise intersection. What extra observation distinguishes them? Try the opening experiment, then follow the same question into [OpenAI’s catalogue](https://localsymmetry.github.io/hidden-information-book/labs/reconstruction-atlas.html#catalogue) and [the Golden Library collaboration described by David Jordan](https://www.anthropic.com/research/tools-for-a-golden-library). The atlas indexes 821 manuscripts in 386 families from the [31 December 2026 OpenAI snapshot](https://github.com/openai/math/blob/a2bbc6fd79ca59f967fa6599169d1e688ca75185/CONTENTS.md). Its other release readings are selective. Check each formal result against its precise statement and revision. The catalogue and diagrams use JavaScript. They run locally after you save the HTML. Only source links need a connection.

## Returning to research

**[Research compute access directory](https://github.com/LocalSymmetry/gnomon-public/blob/main/docs/research-compute-access.md)** is a living resource for academics returning to research, unaffiliated researchers and open-source maintainers. Compare accelerators, allocations, API credits, cloud programs and coding tools. Read the prominent **Last updated** and **Provider terms last checked** dates at the top of the directory before applying.

[Read the companion's research access guide](https://localsymmetry.github.io/hidden-information-book/companion.html#research-access-and-funding) or [start a five-minute experiment](https://github.com/LocalSymmetry/gnomon-public/blob/main/docs/researcher-guide.md). You can contribute with a pencil or laptop before you receive any funding.

## Research companion · 14 studies

The [second volume of *Hidden Information*](https://localsymmetry.github.io/hidden-information-book/companion.html) is a research compendium for mathematicians and other STEM researchers. Start with a question, follow a proof or inspect a recorded experiment. Each study links back to its starting chapter.

| Try a question | Open the study |
|---|---|
| How many noisy sensors keep the expected squared error finite? | [Study 1 · Sensor budgets](https://localsymmetry.github.io/hidden-information-book/study01.html#sensors-with-different-fields-of-view) |
| Do six people give fifteen independent comparisons? | [Study 2 · Testing a ranking](https://localsymmetry.github.io/hidden-information-book/study02.html#are-fifteen-pairs-fifteen-trials) |
| Can reordering layers change how much noise they amplify? | [Study 8 · A stack or a tree](https://localsymmetry.github.io/hidden-information-book/study08.html#same-blocks-different-order) |
| Does a learned edit beat a simple average? | [Study 14 · The control that won](https://localsymmetry.github.io/hidden-information-book/study14.html#the-control-that-won) |

[Browse the 14 studies](book/RESEARCH_COMPANION.md) · [Check an experiment](https://localsymmetry.github.io/hidden-information-book/records.html) · [See which predictions failed](https://localsymmetry.github.io/hidden-information-book/negative-results.html) · [Start with ordinary hardware](https://github.com/LocalSymmetry/gnomon-public/blob/main/docs/consumer-compute-guide.md)

### Four parts of the research companion

- [Study 1](https://localsymmetry.github.io/hidden-information-book/companion.html#i-measurements-under-noise) counts how many noisy sensors each family must supply.
- [Studies 2–4](https://localsymmetry.github.io/hidden-information-book/companion.html#ii-evidence-for-a-hidden-signal) test changes in rank, messages and neuron activity.
- [Studies 5–10](https://localsymmetry.github.io/hidden-information-book/companion.html#iii-what-a-task-forces-a-network-to-store) ask what a network has to store to support edits, noisy computation and later reads.
- [Studies 11–14](https://localsymmetry.github.io/hidden-information-book/companion.html#iv-repeated-computation) follow a correction through repeated passes.

Chapter 6 gives the linear recovery rule. Chapters 14, 15 and 18 each keep one main result. The [shared theorem index](book/reference/THEOREMS.md) points to the remaining results in the companion. The [appendix](book/APPENDIX_TOOLKIT_AND_GLOSSARY.md) collects notation, worked calculations, nine Python labs and the scope of the formal proofs.

## What comes back on the next pass?

[Read all 72 contributions](https://localsymmetry.github.io/hidden-information-book/study13.html#fig-signed_writes) to a final answer, then [put the two probabilities back](https://localsymmetry.github.io/hidden-information-book/labs/loop-returns.html). Can you still tell which letter the model will choose? [Study 13](https://localsymmetry.github.io/hidden-information-book/study13.html) traces the signs. [Study 14](https://localsymmetry.github.io/hidden-information-book/study14.html) compares a learned edit with averaging the unedited margins. [Public log and illustrated note](https://github.com/LocalSymmetry/gnomon-public/blob/main/RESEARCH_LOG.md) · [Check the numbers](labs/recordings/check_ouro.py)

## A question from Chapter 8

Put a mass of +1 at each vertex of an equilateral triangle centered at zero. Give the opposite three vertices mass −1 each. Can a ReLU network detect the difference? Read down the fourth column, then try the same question with three points on a ray.

[![Figure 8.3. A single ReLU layer misses both patterns. Two layers can detect the triangles. A variable bias also reveals the balanced ray.](book/figures/activation_atlas.png)](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#figure-activation_atlas)

The [figure index](https://localsymmetry.github.io/hidden-information-book/figures.html) lists 42 comparisons, including 23 you can change. Try [a third answer order](https://localsymmetry.github.io/hidden-information-book/ch14.html#worked-seats), [a rotation](https://localsymmetry.github.io/hidden-information-book/ch15.html#worked-mixing) or [the cost of drift](https://localsymmetry.github.io/hidden-information-book/ch18.html#fig-fig07_loops_horizon). In [Figure 8.3](https://localsymmetry.github.io/hidden-information-book/ch08.html#fig-activation_atlas), select a cell to see a calculation or the reason every permitted measurement gives zero. Use the arrow keys to compare neighbors. In the manuscript, expand the text table below the figure. [Figure 8.4](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#figure-activation_reference) gives the quantities each family recovers and one change it misses when such a change exists.

## Finding your way

The [reading guide](book/SOURCES.md#books-to-read-alongside-this-one) pairs nine related books with questions from the chapters. In [Figure 19.3](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#figure-cache_corners), try replacing four keys with two. Can another slot reveal which memory you used?

For another example of the geometry, compare [six river reports](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#figure-river_table). The dots, line segments and open endpoint show exactly which days would give the same reading as Monday.

Each web chapter has an outline and an illustrated glossary. Select a dotted term to see its definition, example and source. The [21 short guides](book/guides/) each end with a question and a worked answer. In the web book, press `/` to search by name, theorem or figure number.

**[Part I · When Your Data Contains an Answer Your Model Cannot See](book/PART_1_DATA_MODELS.md)**

- [1. Where Information First Disappears](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-1)
- [2. When Tables Lie Without Containing a Single Wrong Number](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-2)
- [3. Why Timing Is Information](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-3)

**[Part II · Enough Information Is Not the Same as Reliable Information](book/PART_2_RELIABLE_INFORMATION.md)**

- [4. Bits, Surprise, and Invisible Interactions](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-4)
- [5. Can You Trust Your Measurements?](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-5)
- [6. Why Some Recoverable Answers Are Practically Unrecoverable](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-6)

**[Part III · Why Neural Activations See Different Shapes](book/PART_3_ACTIVATION_GEOMETRY.md)**

- [7. ReLU, Sigmoid, and the Shapes They Can Detect](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-7)
- [8. A General Theory of What an Activation Can See](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-8)
- [9. What Biases and Gates Change](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-9)
- [10. Why a Weak Signal Is Easy to Miss](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-10)
- [11. Curvature, Frequencies, and Hidden Interactions](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-11)

**[Part IV · How Neural Networks Learn Hidden Information](book/PART_4_NEURAL_LEARNING.md)**

- [12. What Neural Networks Learn First](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-12)
- [13. When Learning One Pattern Prevents Learning Another](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-13)
- [14. How to Know Whether a Hidden Signal Is Real](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-14)

**[Part V · How to Change a Neural Network Without Losing What Matters](book/PART_5_HIDDEN_SYMMETRIES.md)**

- [15. Different Parameters, the Same Computation](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-15)
- [16. Quantization Is a Discrete Decision Problem](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-16)
- [17. The Token That Was Almost Invisible](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-17)
- [18. When a Transformer Thinks Twice](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-18)

**[Part VI · What a Smaller Transformer Cache Can Lose](book/PART_6_KV_CACHE_REDUCTION.md)**

- [19. Attention Is a Reverse Measurement System](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-19)
- [20. What a Transformer Actually Needs to Remember](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-20)
- [21. The Limit: What No Compression Method Can Remove](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-21)

Each part ends with four problems and worked solutions.

## Checking the claims

Lean has checked steps for **all 45 numbered theorems and the Gaussian rule U.5**. The author is still comparing the formal statements with the text. The [proof index](book/reference/THEOREMS.md#what-lean-checks) describes each check and links the public sources for 15 numbered results and U.5. The [Lean notes](formal/NEON.md) explain the separate runs, the pending combined build and how to rerun the [public audit](formal/check.py).

The [comparison notes](labs/attribution/README.md) give references, dated statements, search queries and small checks.

Read the [measurements](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#measurements) alongside the [failed predictions](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md#failed-predictions). In Chapter 17, for example, one encoder reduced mean token KL by 25.10% at the same byte count. On 500 multiple-choice questions it gained 30 correct answers and lost 48. The [source notes](book/SOURCES.md) and [data file](docs/evidence.json) identify the experiments and their limits.

```bash
python -m pip install -r labs/requirements.txt
python labs/run_all_book_labs.py
python labs/attribution/check.py
python labs/chapter18/check.py
python labs/verify_unified_theory_lab.py
python labs/verify_edition2_labs.py
python labs/verify_practice_problems.py
python labs/recount/check.py
python labs/evidence/2026-12-31-ch17-keys/check.py
python scripts/check_activation_tables.py
```

The [lab notes](labs/README.md) describe the separate training and replay scripts. The short checks above run the nine embedded examples and selected calculations. The activation checks compare the diagram entries at 1,024 choices of weights and recompute the ranks on seven points. The proofs in Chapters 7–9 explain which cancellations hold at every weight. The [recount](labs/recount/README.md) recomputes the intervals and $p$ values in Chapters 17, 18 and 20 from the recorded counts. The [key comparison](labs/evidence/2026-12-31-ch17-keys/README.md) recounts which change repaired the keys in Chapter 17. The [digit comparison](labs/comparison/README.md) trains nine small networks and shows when a hidden layer adds nothing. Some historical model runs are available only as reports.

## Experiments in the book and companion

### Testing what the model can still read

[Chapter 14](https://localsymmetry.github.io/hidden-information-book/ch14.html) follows a digit classifier through parity training. [Study 5](https://localsymmetry.github.io/hidden-information-book/study05.html) designs a feature bank for two bounded readers. [Study 11](https://localsymmetry.github.io/hidden-information-book/study11.html) measures how much two fitted linear corrections can share. [Run the labs](labs/README.md) to reproduce both handwriting tests. [Theorem 14.1](https://localsymmetry.github.io/hidden-information-book/study02.html#the-cost-of-a-lost-rank) computes the smallest divergence that can dislodge a preferred answer.

### Changing one fact

[Try the recorded experiment](https://localsymmetry.github.io/hidden-information-book/labs/two-boxes.html). A decoder can report two different letters and still say they match. [Study 3](https://localsymmetry.github.io/hidden-information-book/study03.html#can-we-change-one-fact) explains the experiment. [Study 6](https://localsymmetry.github.io/hidden-information-book/study06.html#editing-one-fact-at-a-time) proves an exact limit on independent linear edits. The [gap analysis](labs/boundary/Gaps.md) links the proofs, shortcuts, limits and proposed next experiments.

### Twelve probes of a signal

[Try the two switches and the two circuits](https://localsymmetry.github.io/hidden-information-book/labs/probes.html). [Twelve probes](labs/boundary/Probes.md) distinguish answer, address, table and enabling effects. [Proofs](labs/boundary/Switchboard.md) give the stronger threshold when the reader table is accessible and the exact cost of changing partners. Run `python labs/boundary/check_probes.py` for the synthetic controls. The [Qwen comparison](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/community) tests the first switchboard prediction on held-out prompts.

### Explanations and interventions

[Read the Qwen comparison](labs/community/README.md) or run `python labs/community/recount.py` to audit 1,024 copying prompts and 2,048 prose contexts. We adapted the Goodfire intervention tests, kept failures in the denominator and tested our own edits separately. Neither refinement cleared the predeclared improvement threshold.

The [recorded drawer experiment](labs/recordings/feature-role.html) and [full analysis](labs/recordings/Feature-Roles.md) follow the same 66 neurons through the questions in Study 4.

### One division at readout

[Try the fourteen-bit lab](https://localsymmetry.github.io/hidden-information-book/labs/one-division.html). [Study 7](https://localsymmetry.github.io/hidden-information-book/study07.html#what-does-one-division-buy) asks what a representation must preserve under every legal write. The [companion notes](labs/boundary/README.md) give the ring algorithm, stability and width proofs, a formal check of future equivalence, and the limits of attention merging.

### Noise after one layer

[Try the attention lab](https://localsymmetry.github.io/hidden-information-book/labs/head-gain.html). Flip one switch and vary the noise after each attention head. [Study 7](https://localsymmetry.github.io/hidden-information-book/study07.html#a-polynomial-reader) derives the tradeoff between memory and multiplication. The [proofs and scripts](labs/boundary/README.md) calculate the most robust exact one-layer answers in two settings and build a tree that protects the sign through repeated operations.

### A different order for the same blocks

[Reorder the same residual blocks](https://localsymmetry.github.io/hidden-information-book/labs/composition.html). Two networks return every input unchanged. An error between layers can still have very different effects. [Study 8](https://localsymmetry.github.io/hidden-information-book/study08.html#shortcuts-and-sensitivity) explains how the paths across depth and between positions work together. [Proofs and checks](labs/boundary/Composition.md) give an exact example and a test for several task directions at once.

### Noise in trees and shared keys

[Try two design problems](https://localsymmetry.github.io/hidden-information-book/labs/selectivity.html). When does a deeper tree make fewer errors? Which attention heads can share keys? [Study 8](https://localsymmetry.github.io/hidden-information-book/study08.html#the-order-of-the-computation) starts with four bits. The [companion](labs/boundary/Selectivity.md) solves the matching problem for any number of pairs, derives a local test for noisy bilinear networks and gives a score-based rule for grouping attention heads. [Reproduce the examples](labs/boundary/check_selectivity.py) with Python and NumPy.

### Can a task force a residual stream?

[Try the third command](https://localsymmetry.github.io/hidden-information-book/labs/overlap.html). Two machines agree on every input to the first two commands. The third forces both the shared computation and which value the small branch reads. [Study 9](https://localsymmetry.github.io/hidden-information-book/study09.html#two-paths-and-three-commands) gives the proof. See [the update and attention results](labs/boundary/Overlap.md), [composition on shared graphs](labs/boundary/Channels.md) and [the runnable checks](labs/boundary/check_overlap.py).

### Which two cells would you read?

[Compare a star, a chain and a triangle](https://localsymmetry.github.io/hidden-information-book/labs/cells.html). [Study 10](https://localsymmetry.github.io/hidden-information-book/study10.html#reconstructing-a-shared-path-from-two-reads) derives a shared memory cell and addressed reads without assuming a separate path for each. [Proofs](labs/boundary/Cells.md) · [Adaptive reads](labs/boundary/Adaptive.md) · [Counting in Lean](labs/boundary/Star.lean) · [Reproducible checks](labs/boundary/check_cells.py).

### Before the sign arrives

In [Study 12](https://localsymmetry.github.io/hidden-information-book/study12.html), borrow keys or values from a second calculation. [The recorded pairs and checks](labs/recordings/) accompany the Qwen and Glimmer examples. Run `python labs/recordings/check.py` for the counts.

## Editing and building the book

Edit the six `book/PART_*.md` sources, the [studies](book/companion/), the [preface](book/00_PREFACE_AND_TOC.md), the [appendix](book/APPENDIX_TOOLKIT_AND_GLOSSARY.md), the [reference tables](book/reference/) and the [guides](book/guides/). The site and both continuous manuscripts are generated files. Use Python 3.10 or later and the checked-in illustrations.

```bash
python scripts/build_site.py
python scripts/assemble_book.py
python scripts/check_reader.py
python scripts/export_reader.py ../Hidden-Information.html
```

The last command creates one self-contained HTML file for both volumes. It needs JavaScript and includes the fonts, search index, interactive figures and web labs. The two continuous Markdown files link to the included pages in `docs/`. Leave the two folders together when moving a checkout. Choose a new output filename for each export. The static site in `docs/` also works with JavaScript disabled. Worked examples take the place of controls.

To read the site from a checkout, run `python -m http.server 8000 --bind 127.0.0.1 --directory docs` and open [the preface](http://127.0.0.1:8000/).

For diagrams use `<!-- FIG:key -->` in a chapter and add the drawing to [svg_figures.py](scripts/svg_figures.py). See [activation_atlas.py](scripts/activation_atlas.py) for the 60-cell comparison, [activation_reference.py](scripts/activation_reference.py) for its geometric key and [river_table.py](scripts/river_table.py) for the 30 recovery questions. The other comparisons are in [visual_tables.py](scripts/visual_tables.py) and [comparison_plates.py](scripts/comparison_plates.py). The experiments use `<!-- EXPLORE:key -->`, [interactive_figures.py](scripts/interactive_figures.py), [figures.js](scripts/figures.js) and [static_examples.py](scripts/static_examples.py). Glossary drawings come from [guide_drawings.py](scripts/guide_drawings.py).

### Web and print checks

Use Playwright for the browser tests and PyMuPDF and ReportLab for the PDF editions. The scripts use Chromium on the system path if available. Otherwise install the Playwright browser with `python -m playwright install chromium`.

```bash
python -m pip install playwright "PyMuPDF>=1.24" reportlab
```

After editing a drawing, rebuild the site first. Run the following from the repository root. The browser checks serve `docs/` on loopback and block external requests. Use the single-file reader created above for the last check.

```bash
python scripts/render_illustrations.py
python scripts/assemble_book.py
python scripts/check_reader.py
python scripts/check_guides.py
python scripts/check_figures.py
python scripts/check_visual_tables.py
python scripts/check_loop_figures.py
python labs/recordings/check_ouro.py
python scripts/check_offline.py ../Hidden-Information.html
```

The print export uses the same chapter text and diagrams. Each part opener links to the illustrations in that part. Every figure and theorem has a bookmark. Links to the other volume open the corresponding page on the web. The separate two-sided sheet starts with the general geometric tests from Figure 8.4 and gives the five examples from Figure 8.3 on the back.

```bash
python scripts/export_print.py ../Hidden-Information.pdf
python scripts/check_print.py ../Hidden-Information.pdf
python scripts/export_print.py --companion ../Hidden-Information-Research-Companion.pdf
python scripts/check_print.py ../Hidden-Information-Research-Companion.pdf
python scripts/export_tables.py ../Chapter-8-tables.pdf
```

The [citation file](CITATION.cff) identifies the published edition. The [book license](LICENSE) covers text and figures under CC BY 4.0 and code under MIT. The bundled fonts and KaTeX retain their [own licenses](scripts/vendor/README.md).
