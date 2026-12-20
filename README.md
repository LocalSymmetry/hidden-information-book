# Hidden Information

### *What Data, Neural Networks, and Transformers Can See — and What They Cannot*

> **Second Edition · Open-Web Release (`Gnomon · Square Tetrad`)** — *LocalSymmetry / Gnomon Research Series (December 2026)*  
> **Live Web Book:** **[https://localsymmetry.github.io/hidden-information-book/](https://localsymmetry.github.io/hidden-information-book/)**  
> *Feedback, issue reports, and mathematical critiques are warmly welcomed.*

A practitioner-first mathematical guide assuming strictly **linear algebra, calculus, probability theory, and statistics** — taking you from SQL `GROUP BY` collisions and fault-tolerant measurement banks to the **General Activation Structure Theorem**, **attention-sink quantization**, **looped Transformers & equal-storage paired codebooks**, and **Transformer KV-cache compression (plus its exact irreducibility floors)**.

> **The Unifying Question:** *Which distinctions in the world survive a representation, under which measurements, at what precision, in the presence of which errors, and at what storage or computational cost?*

---

## Need a definition while you read?

Every chapter ends with its own glossary. Select **Jump to glossary** near the title or scroll past the sources. Each definition is visible, and you can expand its example to see the credits and any diagram. Try the [Chapter 1 glossary](https://localsymmetry.github.io/hidden-information-book/ch01.html#glossary).

For a quick reminder, select a dotted term and close the entry to resume at the same paragraph. The [illustrated glossary](https://localsymmetry.github.io/hidden-information-book/glossary.html) lets you search all 21 chapters. Each [Markdown guide](book/guides/) ends with a question and a worked answer.

Start with [two receipts that produce the same total](https://localsymmetry.github.io/hidden-information-book/guide01.html), [five activation curves and a symmetric ring](https://localsymmetry.github.io/hidden-information-book/guide07.html), or [the cost of editing a memory](https://localsymmetry.github.io/hidden-information-book/guide15.html#future-equivalence).

## How to Read & Review This Repository

1. **Read Online (Live GitHub Pages Web Book — Gnomon *Square Tetrad* Theme):**
   - **[https://localsymmetry.github.io/hidden-information-book/](https://localsymmetry.github.io/hidden-information-book/)** — 67 static HTML pages with a home page, 21 chapters, 21 guides, a glossary index, 6 practice sets with 24 graded exercises and worked solutions, 5 reference hubs, 2 research notes and 10 labs. The web edition includes eleven chapter diagrams, eight interactive figures, local STIX Two Text and Atkinson Hyperlegible Mono fonts, KaTeX math and full-text search (`/`).
2. **Read Directly on GitHub (Markdown):**
   - Full single-file manuscript: **[`book/BOOK_HIDDEN_INFORMATION_COMPLETE.md`](book/BOOK_HIDDEN_INFORMATION_COMPLETE.md)** (`21` chapters + `24` practice problems with worked solutions).
   - Or jump directly to any Part in [`book/`](book/) using the Reading Tracks or Table of Contents below.
3. **Preview Locally or Run the Self-Contained Checks (Python, NumPy and SciPy):**
   ```bash
   python -m http.server 8000 --directory docs   # Open http://localhost:8000/

   pip install -r labs/requirements.txt
   python labs/rank_cost.py                      # Checks the cost of losing ranks in disjoint groups
   python labs/run_all_book_labs.py              # Live-executes all 9 embedded Python blocks
   python labs/verify_unified_theory_lab.py      # 5 FP64 core theory experiments (ACT.1–4, KV.U1–U2)
   python labs/verify_edition2_labs.py           # 4 Edition-2 labs (0.0004% sink, PQ4, coded probes, T*)
   python labs/verify_practice_problems.py       # Checks selected calculations across the 24 practice problems
   ```

---

## Four Reading Tracks (Start Where Your Problem Lives)

| Reading Track | Best For | Direct Links |
|---|---|---|
| **Track 1: Data & Feature Pipelines** | Data scientists, analytics engineers, applied statisticians | [Part I (Ch. 1–3)](book/PART_1_DATA_MODELS.md) → [Part II (Ch. 4–6)](book/PART_2_RELIABLE_INFORMATION.md) → [Ch. 13–14](book/PART_4_NEURAL_LEARNING.md) |
| **Track 2: Neural Activations & Training** | ML engineers, deep learning practitioners | [Part I](book/PART_1_DATA_MODELS.md) → [Part III (Ch. 7–11)](book/PART_3_ACTIVATION_GEOMETRY.md) → [Part IV (Ch. 12–14)](book/PART_4_NEURAL_LEARNING.md) |
| **Track 3: LLM Quantization & Loop Compute** | Inference engineers, compression researchers | [Ch. 6](book/PART_2_RELIABLE_INFORMATION.md) → [Ch. 10](book/PART_3_ACTIVATION_GEOMETRY.md) → [Ch. 14](book/PART_4_NEURAL_LEARNING.md) → [Part V (Ch. 15–18)](book/PART_5_HIDDEN_SYMMETRIES.md) |
| **Track 4: Complete Path to KV Compression** | Full end-to-end theoretical & empirical arc | [Preface](book/00_PREFACE_AND_TOC.md) → Parts I–VI → [Part VI (Ch. 19–21)](book/PART_6_KV_CACHE_REDUCTION.md) → [Appendix](book/APPENDIX_TOOLKIT_AND_GLOSSARY.md) |

---

## Table of Contents (21 Chapters · 6 Parts)

- **[Preface, Reading Tracks & Notation Guard](book/00_PREFACE_AND_TOC.md)**
- **[Part I — When Your Data Contains an Answer Your Model Cannot See](book/PART_1_DATA_MODELS.md)**
  - **Ch. 1:** Where Information First Disappears *(Fibers, Quotients, `U.1-R`, `U.2-R`, First-Loss Breakpoint)*
  - **Ch. 2:** When Tables Lie Without Containing a Single Wrong Number *(Join Fanout, Typed `NULL`s, Transportation Cycles, `rank(P_I C P_J)`)*
  - **Ch. 3:** Why Timing Is Information *(Temporal Binding $R_{\mathrm{ord}}$, Post-Pooling Impossibility, Two-Fiber Shift Paradox)*
- **[Part II — Enough Information Is Not the Same as Reliable Information](book/PART_2_RELIABLE_INFORMATION.md)**
  - **Ch. 4:** Bits, Surprise, and Invisible Interactions *(Hartley vs. Shannon Private Bits, XOR, Walsh Basis)*
  - **Ch. 5:** Can You Trust Your Measurements? *(Shadows, Fault-Tolerant Probe Banks `CODE.U1`, `[18,13,3]_2`, Joint Agreement `CODE.U2-A`, Factorial-Free Mod-2 Hasse Derivatives `CODE.U3-A`)*
  - **Ch. 6:** Why Some Recoverable Answers Are Practically Unrecoverable *(Linear Minimax `U.2-L` $\varepsilon\|BA^\dagger\|_2$, SVD Ellipses, Saturated-Core Stable Dilworth, `30 → 35 → 40` Cliff)*
- **[Part III — Why Neural Activations See Different Shapes](book/PART_3_ACTIVATION_GEOMETRY.md)**
  - **Ch. 7:** ReLU, Sigmoid, and the Shapes They Can Detect *(Parity Channels, Unoriented Lines, Antipodal Pairs)*
  - **Ch. 8:** A General Theory of What an Activation Can See *(`ACT.MASTER` Part I, Four Radial Regimes, One-Sided Smooth Rigidity `ACT.1g+`, Log-Periodic Counterexamples)*
  - **Ch. 9:** What Biases and Gates Change *(Affine Lifting, Gating Pullback $P \leftrightarrow D$, Deep Bias-Free ReLU Ray Wall)*
  - **Ch. 10:** Why a Tiny Direction Can Dominate a Network *(Normalized Probe Gain, Limiting `199×` Squared-Correlation Ratio, Small-Bias Collapse, RMSNorm Jacobian $DN(k)$)*
  - **Ch. 11:** Curvature, Frequencies, and Hidden Interactions *(Radon Curvature Transfer $\int H_w \phi''$, Hermite Spectra, Walsh Finite Differences)*
- **[Part IV — How Neural Networks Learn Hidden Information](book/PART_4_NEURAL_LEARNING.md)**
  - **Ch. 12:** What Neural Networks Learn First *(Spectral Learning Speed, SwiGLU Binding Leap, Fidelity Debt)*
  - **Ch. 13:** When Learning One Pattern Prevents Learning Another *(Riccati Dynamics and Unequal Learning Times, Coverage vs. Weight Decay, Environment Agreement, `ShiftDepth` Shortcut Catch)*
  - **Ch. 14:** How to Know Whether a Hidden Signal Is Real *(Empirical Whitening, Dense-Signal Floors, Four-Certificate Gate, Denominator Traps, `BF16` Precision Audits)*
- **[Part V — How to Change a Neural Network Without Losing What Matters](book/PART_5_HIDDEN_SYMMETRIES.md)**
  - **Ch. 15:** Different Parameters, the Same Computation *(Operator-Quotient Gauges, $\mathrm{GL}_d$ Hankel Balancing, Latent Truncation)*
  - **Ch. 16:** Quantization Is a Discrete Decision Problem *(Schur Complements, 2D Kronecker-GPTQ, Compensation-Shadow Inversion, `Q.DISC-A` Gauge Falsification)*
  - **Ch. 17:** The Token That Was Almost Invisible *(`0.0004%` Attention-Sink Collapse, Stratified Trace-Normalized Curvature, Matched-Byte Wins, MILP Regret `Q.RD`, KL vs. Decision Margins `Q.KL-FLIP`)*
  - **Ch. 18:** When a Transformer Thinks Twice *(Looped Spherical Geometry, Coherent Perturbation Resonance `L.4/Q.10`, Equal-Storage Paired Codebooks `U.L3`, Finite Optimal Depth `U.L4`, Channel vs. Reasoning)*
- **[Part VI — Why Transformer KV Caches Can Be Much Smaller](book/PART_6_KV_CACHE_REDUCTION.md)**
  - **Ch. 19:** Attention Is a Reverse Measurement System *(Exponential-Ratio Equality `KV.U1-E`, Smooth Moment Collapse, Tropical Needles, Shift-Invariant Span $R_g$)*
  - **Ch. 20:** What a Transformer Actually Needs to Remember *(Prior-Anchored Dual-Ridge `PA-AM`, GQA Coupled Empirical Bayes + Frozen Values, `V–O` Rank, `3:1` Hybrid Recurrent Causal Cuts)*
  - **Ch. 21:** The Limit: What No Compression Method Can Remove *(Four-Axis Error Certificates, Exact Packed Memory Accounting, Orthogonal-Needle Floor `KV.U2-R`, Natural-Context Hypothesis)*
- **[Appendix — Mathematical Toolkit, Graduate-Term Bridge, Lab Index & Formal Registry](book/APPENDIX_TOOLKIT_AND_GLOSSARY.md)**

---

## Experiments in chapter order

### Where did the distinction go?

[Chapter 14](https://localsymmetry.github.io/hidden-information-book/ch14.html) follows a digit classifier through parity training. [Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html) designs a feature bank for two bounded readers. [Chapter 18](https://localsymmetry.github.io/hidden-information-book/ch18.html) measures how much two fitted linear corrections can share. [Run the labs](labs/README.md) to reproduce both handwriting tests. [Theorem 14.1](https://localsymmetry.github.io/hidden-information-book/ch14.html#how-much-loss-buys-a-change-of-rank) computes the smallest divergence that can dislodge a preferred answer.

### Can you change one fact?

[Try the recorded experiment](https://localsymmetry.github.io/hidden-information-book/labs/two-boxes.html). A decoder can report two different letters and still say they match. [Chapter 14](https://localsymmetry.github.io/hidden-information-book/ch14.html#can-we-change-one-fact) explains the experiment. [Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#which-facts-can-we-move-separately) proves an exact limit on independent linear edits. The [gap analysis](labs/boundary/Gaps.md) links the proofs, shortcuts, limits and proposed next experiments.

### What does the signal carry?

[Try the two switches and the two circuits](https://localsymmetry.github.io/hidden-information-book/labs/probes.html). [Twelve probes](labs/boundary/Probes.md) distinguish answer, address, table and enabling effects. [Proofs](labs/boundary/Switchboard.md) give the stronger threshold when the reader table is accessible and the exact cost of changing partners. Run `python labs/boundary/check_probes.py` for the synthetic controls. The [Qwen comparison](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/community) tests the first switchboard prediction on held-out prompts.

### Can a neuron group explain an answer and move it?

[Read the Qwen comparison](labs/community/README.md) or run `python labs/community/recount.py` to audit 1,024 copying prompts and 2,048 prose contexts. We adapted the Goodfire intervention tests, kept failures in the denominator and tested our own edits separately. Neither refinement cleared the predeclared improvement threshold.

The [recorded drawer experiment](labs/recordings/feature-role.html) and [full analysis](labs/recordings/Feature-Roles.md) follow the 66 neurons through the questions in Chapter 14.

### What does one division buy?

[Try the fourteen-bit lab](https://localsymmetry.github.io/hidden-information-book/labs/one-division.html). [Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#what-does-one-division-buy) asks what a representation must preserve under every legal write. The [companion notes](labs/boundary/README.md) give the ring algorithm, stability and width proofs, a formal check of future equivalence, and the limits of attention merging.

### How fragile is one layer?

[Try the attention lab](https://localsymmetry.github.io/hidden-information-book/labs/head-gain.html). Flip one switch and vary the noise after each attention head. [Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#how-much-does-multiplication-save) derives the tradeoff between memory and multiplication. The [proofs and scripts](labs/boundary/README.md) calculate the most robust exact one-layer answers in two settings and build a tree that protects the sign through repeated operations.

### Why do shortcuts help?

[Reorder the same residual blocks](https://localsymmetry.github.io/hidden-information-book/labs/composition.html). Two networks return every input unchanged. An error between layers can still have very different effects. [Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#why-do-shortcuts-help) explains how the paths across depth and between positions work together. [Proofs and checks](labs/boundary/Composition.md) give an exact example and a test for several task directions at once.

### What should a network keep?

[Try two design problems](https://localsymmetry.github.io/hidden-information-book/labs/selectivity.html). When does a deeper tree make fewer errors? Which attention heads can share keys? [Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#what-should-a-network-keep) starts with four bits. The [companion](labs/boundary/Selectivity.md) solves the matching problem for any number of pairs, derives a local test for noisy bilinear networks and gives a score-based rule for grouping attention heads. [Reproduce the examples](labs/boundary/check_selectivity.py) with Python and NumPy.

### Can a task force a residual stream?

[Try the third command](https://localsymmetry.github.io/hidden-information-book/labs/overlap.html). Two machines agree on every input to the first two commands. The third forces both the shared computation and which value the small branch reads. [Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#can-a-task-force-a-residual-stream) gives the proof. See [the update and attention results](labs/boundary/Overlap.md), [composition on shared graphs](labs/boundary/Channels.md) and [the runnable checks](labs/boundary/check_overlap.py).

### Which two cells would you read?

[Compare a star, a chain and a triangle](https://localsymmetry.github.io/hidden-information-book/labs/cells.html). [Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#can-we-find-the-shared-path-without-drawing-it-first) derives a shared memory cell and addressed reads without assuming a separate path for each. [Proofs](labs/boundary/Cells.md) · [Adaptive reads](labs/boundary/Adaptive.md) · [Counting in Lean](labs/boundary/Star.lean) · [Reproducible checks](labs/boundary/check_cells.py).

### What must stay available until the sign arrives?

In Chapter 18, borrow keys or values from a second calculation. [The recorded pairs and checks](labs/recordings/) accompany the Qwen and Glimmer examples. Run `python labs/recordings/check.py` for the counts.

---

## Epistemic Standards & Negative Results First

The chapters use evidence tags (`[PROVED]`, `[FORMALIZED]`, `[NUMERICALLY CHECKED]`, `[PREREGISTERED]`, `[EMPIRICAL]`, `[COUNTEREXAMPLE]`, `[FAILED GATE]`, `[OPEN]`), and failed preregistered gates appear alongside wins — including:
- `IQ3_XXS` reducing 5-domain KL by **`-25.10%`** while failing our `MMLU-Pro` guardrail (`-3.6 pp`, two-sided sign test `p = 0.0535`) — diagnosed via `Q.KL-FLIP`.
- Probe-calibrated `Gnomon-RD` MILP reallocation increasing held-out KL **`+9.16%`** vs. a stronger uniform native encoder at exact matched bytes — diagnosed via `Q.RD`.
- Stock native GGML pre-quantization gauges degrading perplexity (`+288%` to `+1,362%`) even where PyTorch compensated GPTQ improved (`-3.97%`) — classified via `Q.DISC-A`.
- Looped Stage 2 `O(1)` sidecar reopening the causal cut (`0.0 → 0.496`) while test-time ablation did not reduce task accuracy (`23.4%` vs. `21.1%`) — proving *communication channel $\neq$ learned reasoning circuit*.

See the [chapter sources and contributions](https://localsymmetry.github.io/hidden-information-book/sources.html), the [evidence manifest](docs/evidence.json) and [Appendix E](https://localsymmetry.github.io/hidden-information-book/appendix.html#appendix-e-what-the-lean-files-establish). The [Lean file](formal/ActivationStructure.lean) contains 26 theorem statements. Its [build log](formal/ActivationStructure_lean.log) reports axioms for 22 declarations.

After editing the chapter sources run `python scripts/assemble_book.py` and `python scripts/build_site.py` from the repository root.

---

## Repository Layout

```text
hidden-information-book/
├── book/        # Complete Markdown manuscript (8 modular parts + assembled single file)
├── docs/        # Static web book with 67 pages, 19 chapter figures, 21 guides, 10 labs and 24 problems
├── labs/        # Deterministic pure-Python/NumPy verification scripts + 24-problem answer checker (< 5s)
├── formal/      # Machine-checked Lean 4.33 core + build/axiom log
├── scripts/     # Reproducible static-site generator (rebuilds docs/ from book/)
├── CITATION.cff # Machine-readable citation metadata
└── LICENSE      # CC BY 4.0 (text & figures) / MIT (code & web generator)
```

---

## Rebuilding the Web Book (`docs/`)

After changing a chapter or figure, rebuild the continuous manuscript and the static HTML site together. Run `python scripts/check_reader.py` to check the links and search targets. To make a self-contained reading copy, run `python scripts/export_reader.py ../Hidden-Information.html` with a new output filename.

```bash
python scripts/assemble_book.py
python scripts/build_site.py
python scripts/check_reader.py
```

The [reading map](docs/index.html#interactive-figures) gives one interactive question per part. The [experiments](docs/index.html#recorded-labs) follow chapter order. Search for a figure or theorem by its number to jump to it. Readers can use a pointer, touch or the keyboard. Each experiment has a worked example for print, Markdown and browsers with JavaScript disabled.

Edit the diagrams in `scripts/svg_figures.py` and `scripts/activation_geometry.py`, the interactive questions and worked examples in `scripts/interactive_figures.py`, and the controls and styles in `scripts/figures.js` and `scripts/figures.css`. Place a figure in a chapter with `<!-- FIG:key -->` or `<!-- EXPLORE:key -->`. [Third-party files and licenses](scripts/vendor/README.md) travel with the site.

Edit the 116 glossary entries in `book/guides/01.md` through `21.md`. Keep the definition, worked example, optional plot and credit in separate paragraphs, then finish the guide with a question and its answer. The build draws the 55 illustrations in `scripts/guide_drawings.py` as standalone SVGs for Markdown and embeds them in each web guide. `scripts/chapter_guides.py` validates the sources and builds navigation and search entries.

For the optional browser checks, install Playwright for Python and Chromium. Run `python scripts/check_guides.py` for the glossary, links, search, keyboard behavior and layouts. Run `python scripts/check_figures.py`. The check serves `docs/` temporarily on loopback and blocks outbound requests. It covers all 2,406 activation settings, 4,096 two-box edits, 512 before-and-after decoder states, 16,384 editable memories and 448 head-gain cases. The switchboard lab lives in `labs/boundary/probes.html`. The two-read memory lab lives in `labs/boundary/cells.html`. The shared paths lab lives in `labs/boundary/overlap.html`. The architecture lab lives in `labs/boundary/selectivity.html`. The composition lab lives in `labs/boundary/composition.html`. The attention lab lives in `labs/boundary/head-gain.html`. The two-box template lives in `labs/boundary/lab-base.html`. The decoder replay with its measured records lives in `labs/decoder_bridge/decoder-bridge.html`.

When ready to publish publicly on GitHub Pages, enable **Settings → Pages → Source: `Deploy from a branch` → `main` / `/docs`**.

---

## How to Cite

See [`CITATION.cff`](CITATION.cff) or use:

```bibtex
@book{localsymmetry2026hiddeninfo,
  title     = {Hidden Information: What Data, Neural Networks, and Transformers Can See -- and What They Cannot},
  author    = {{LocalSymmetry / Gnomon Research Series}},
  edition   = {2nd (Public Open-Web Edition)},
  year      = {2026},
  month     = {December},
  url       = {https://localsymmetry.github.io/hidden-information-book/}
}
```
