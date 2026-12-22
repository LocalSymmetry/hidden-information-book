# Where the results come from

Start with a chapter below. The first link in each note goes to the current text. Beside each numbered result is a dated version from the book’s history. To check a claim of priority, compare the hypotheses and conclusion with the earlier papers linked in the note. A date in this repository establishes when a statement appeared here.

**A short example.** A stochastic matrix with a stochastic inverse is a permutation. In [Study 3](https://localsymmetry.github.io/hidden-information-book/study03.html#theorem-14-3) allow each row a small probability of error. The [Chapter 14 note](14.md) identifies the exact theorem and derives a quantitative bound for the encoder. A good average across rows would leave the worst row uncontrolled.

| Chapter and comparison notes | Results and further reading |
|---|---|
| [1. Where Information First Disappears](01.md) | 1.1, 1.2 |
| [2. When Tables Lie Without Containing a Single Wrong Number](02.md) | 2.1 |
| [3. Why Timing Is Information](03.md) | 3.1, 3.2 |
| [4. Bits, Surprise, and Invisible Interactions](04.md) | Worked examples |
| [5. Can You Trust Your Measurements?](05.md) | 5.1 |
| [6. Why Some Recoverable Answers Are Practically Unrecoverable](06.md) | 6.1 and U.5 · [Study 1](https://localsymmetry.github.io/hidden-information-book/study01.html) |
| [7. ReLU, Sigmoid, and the Shapes They Can Detect](07.md) | Worked examples |
| [8. A General Theory of What an Activation Can See](08.md) | 8.1, 8.2 |
| [9. What Biases and Gates Change](09.md) | Worked examples |
| [10. Why a Tiny Direction Can Dominate a Network](10.md) | Worked examples |
| [11. Curvature, Frequencies, and Hidden Interactions](11.md) | Worked examples |
| [12. What Neural Networks Learn First](12.md) | Worked examples |
| [13. When Learning One Pattern Prevents Learning Another](13.md) | Worked examples |
| [14. How to Know Whether a Hidden Signal Is Real](14.md) | 14.1–14.4 · [Studies 2–4](https://localsymmetry.github.io/hidden-information-book/study02.html) |
| [15. Different Parameters, the Same Computation](15.md) | 15.1–15.19 · [Studies 5–10](https://localsymmetry.github.io/hidden-information-book/study05.html) |
| [16. Quantization Is a Discrete Decision Problem](16.md) | 16.1 |
| [17. The Token That Was Almost Invisible](17.md) | 17.1, 17.2, 17.3 |
| [18. Looped transformers](../chapter18/README.md) | 18.1–18.7 · [Studies 11–14](https://localsymmetry.github.io/hidden-information-book/study11.html) |
| [19. Attention Is a Reverse Measurement System](19.md) | 19.1 |
| [20. What a Transformer Actually Needs to Remember](20.md) | Worked examples |
| [21. The Limit: What No Compression Method Can Remove](21.md) | 21.1 |

## Running the checks

From the root of the book repository with Python 3.10 or later, install NumPy and SciPy once. The calculations run on a CPU with no network, datasets or model weights.

```sh
python3 -m pip install -r labs/requirements.txt
python3 labs/attribution/check.py
python3 labs/chapter18/check.py
```

The [first script](check.py) checks examples and specific steps for 20 chapters. The [second](../chapter18/check.py) covers Chapter 18. Sample checks include the six permutation tables in Chapter 2, a failure of Gaussian reasoning on fair signs, both directions of KL pooling, every binary pair bijection in 14.4, all 15 labeled trees in 15.11 and the closest pair among 16 four-slot caches in Chapter 21. Some calculations use exact fractions. Others use floating point quadrature, matrix operations or small optimization problems. These tests can expose errors in the text. They cannot prove a general theorem or reproduce a historical experiment.

For machine-checked results, see the [theorem index](../../book/reference/THEOREMS.md#what-lean-checks) and [Lean instructions](../../formal/NEON.md). For the observations behind the book, use the [measurement records](../../book/reference/EVIDENCE.md) and [replay scripts](../recordings/).

## Search method and limits

We used the [22 December 2026 text](https://github.com/LocalSymmetry/hidden-information-book/tree/01b7116aed1a9d7a9e520d4bf306d17773291ac4/book) as the starting point for the 20 notes. We looked for equivalent statements, weaker versions, earlier special cases and alternative names. For example, the comparisons around Chapter 15 range from filter roundoff to nonlinear widths and continuous memory. The new studies retain the original result numbers. The history links point to specific drafts and can predate later clarifications.

- [The query log for these 20 chapters](search.csv) records 52 arXiv queries and 48 Crossref queries on 22 December 2026. The 1,679 returned records include duplicates and off-topic hits. Two queries returned nothing. The API totals are estimates of the size of a result set. We examined selected papers, followed references and checked existing citations separately. Bibliographic lookups are outside the search counts.
- [The PDF register](sources.csv) lists the URLs, page counts and SHA-256 digests of 93 PDFs used for these comparisons. The page numbers count from the first page in the PDF, including any cover. Blank page lists indicate a reference to the work as a whole. An unversioned URL can later serve a different file. Publisher and catalogue links also occur in the notes.
- [Chapter 18](../chapter18/README.md) has a separate [query log](../chapter18/search.csv) and proof notes for Studies 11–14.

This was a targeted comparison. A paper using different terminology or assumptions could change the attribution. In particular, priority for the full overlapping-family Gaussian rule and several sharp constants remains open. The [source guide](../../book/SOURCES.md#method-and-limits) describes the earlier reviews and their scope.
