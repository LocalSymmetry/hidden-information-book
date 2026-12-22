# Neon, start here when power returns

The next job is to check that the mathematics a reader sees is what Lean proves. Start with the [practitioner book](https://localsymmetry.github.io/hidden-information-book/). The [research companion](https://localsymmetry.github.io/hidden-information-book/companion.html) keeps the original theorem numbers. The [proof index](../book/reference/THEOREMS.md#what-lean-checks) covers 45 numbered statements. The Gaussian family rule U.5 has its own entry outside that count.

Please bring the first four statements to the human author for comparison before spending the week proving them. Send back a mismatch as soon as you find one. A corrected theorem and a small counterexample are useful outcomes.

The [commands below](#reproduce-the-local-checks) make a Markdown sheet for the author. It pairs each printed claim that has Lean work with the corresponding theorem types, the axioms they depend on and the remaining steps. Start with the four comparisons below. Keep the author’s decision with the exact revision they reviewed.

## First pass

1. **[15.1, balancing and truncation](https://localsymmetry.github.io/hidden-information-book/ch15.html#theorem-15-1).** Keep every positive dimension and both positive definite matrices. The minimum has to be attained for both costs by the same invertible change of coordinates. Prove the nuclear norm bound used by [`balancing_bounds`](Practitioner.lean), the spectral balancing step, and existence of a rotation with constant diagonal in arbitrary dimension. A Hadamard construction alone misses dimensions such as three. Verify the squared tail cost of deletion **before** mixing in the stated output metric. Include zero retained channels and full width.
2. **[U.5, Gaussian families](https://localsymmetry.github.io/hidden-information-book/study01.html#sensors-with-different-fields-of-view).** Start the dependency inventory on day one. This is distinct from [6.1](https://localsymmetry.github.io/hidden-information-book/ch06.html#theorem-6-1), the deterministic pseudoinverse result. State the law of each independent row on its own subspace. Allow overlaps, arbitrary positive real moment orders, and all allowed erasures. Only cuts with positive private dimension constrain the counts. `cut_after_erasure` in [Practitioner.lean](Practitioner.lean) handles the arithmetic on one cut. Prove the rank criterion, both directions of the tail estimate and the moment test, including divergence at equality. State almost sure recovery separately at order zero. Test two identical families, the two crossing planes, and a deficient cut. Keep the fixed-target variant separate. Literature priority is still open.
3. **[14.2, order effects](https://localsymmetry.github.io/hidden-information-book/ch14.html#theorem-14-2).** Derive the centered differences for one cycle of length `k ≥ 2`, allowing a separate common offset in each presentation. Prove reconstruction, both coefficient lists and their multiplicities. Connect them to [`two_row_cost` and `signed_error`](Practitioner.lean). Prove attainment for each specified pair, including the zero gap. One adversarial error vector need not attain all pair bounds at once. A held-out order tests additivity empirically.
4. **[18.2, the stopping rule](https://localsymmetry.github.io/hidden-information-book/ch18.html#theorem-18-2).** Derive the least-squares risk and the drift second moment from the stated assumptions. Connect the result to [`Stopping.risk`](Practitioner.lean) with `n = T − 1` and `r = ρ²`. `Stopping.earliest` covers the first crossing, the earliest minimum and ties. `Stopping.no_drift` covers the zero scale. These start from the formula. Their hypotheses allow `r = 1` as well, so check the specialization to the book’s `ρ > 1`. This theorem concerns a particular drift model. No language-model performance claim follows.

Also review `decoder_iff`, `pair_error`, `worst_error`, `first_loss` and `allocation_regret` against **1.1, 1.2 and 17.3**. They are good short examples for the first statement review. `X` in 1.1 is the admissible domain. In 1.2 the first failing prefix is `n + 1`. In 17.3 a pointwise uniform bound on the common feasible set expresses the supremum condition. Check the interpretation of the supremum for unbounded errors.

Review [16.1](Rounding.lean) with all nearest points retained at ties. The inverse displacement in `rounding_transport` should give exactly the printed transformed quadratic form. In [Chapter 21](https://localsymmetry.github.io/hidden-information-book/ch21.html#the-closest-pair-of-caches), [ResponseGap.lean](ResponseGap.lean) proves two steps in the extra worked example. The number of bits and the singular-value lower bound are separate obligations.

## What to bring to each review

- Link the printed statement at a specific commit. Include the definitions, conventions and hypotheses in the paragraphs just above it.
- Give the Lean path, declaration names and commit. Include the output of `#print` for the top-level declaration with its implicit parameters and `#print axioms` for it and its dependencies. Show a correspondence for each variable, quantifier, assumption and conclusion. List special cases and omitted parts explicitly.
- Challenge both directions. Try zero and boundary parameters, singular or empty instances if admitted, all equality cases and attainability. If the theorem needs an extra assumption, write down the obstruction. Keep that assumption visible until the author resolves it.
- Run the module audit below from a clean checkout. Record versions, commands and the result. A conditional theorem that assumes the missing step is still partial. Do not use `sorry`, `admit`, new axioms, native decision shortcuts or a weaker conclusion to close a gap.
- Ask the human author to compare both statements and record the decision with the commit. Reserve **Fully verified** for a complete checked proof with that review. Use **Partly verified** for identified formal steps or a complete candidate awaiting comparison, and **On paper** when there is no matching checked step here. Keep examples, numerical tests, literature searches and human reviews separate.

Update [the proof index](../book/reference/THEOREMS.md#what-lean-checks) with the exact scope and any outstanding claim. Rebuild the site and both manuscripts. Only after review should the preface count fully verified statements.

## Topology to investigate in parallel

A named search of Mathlib [v4.37.1](https://github.com/leanprover-community/mathlib4/tree/58f6e1abecd1dd1ec62c854c5c1d0aa266502bcf) and [development snapshot](https://github.com/leanprover-community/mathlib4/tree/36878561658c0677ba31eeff99ee19d71aa02b39) on 22 December 2026 found no direct declarations for the three results below. Check again by type and in recent pull requests. Names can change. These five proofs deserve their own dependency plan.

| Study | Missing argument | Work that can start now |
|---|---|---|
| [9 · 15.14](https://localsymmetry.github.io/hidden-information-book/study09.html#theorem-15-14) | Invariance of domain for a continuous injection of equal Euclidean dimensions | Prove local constancy in the remaining blocks given an open image, then use connectedness. |
| [9 · 15.15](https://localsymmetry.github.io/hidden-information-book/study09.html#theorem-15-15) | Brouwer on a closed ball gives surjectivity of a bounded perturbation of a translation | Write the map sending z to y minus the translation and error. Prove it sends the ball into itself. Check both sharp constants, including length two. |
| [10 · 15.17](https://localsymmetry.github.io/hidden-information-book/study10.html#theorem-15-17) | Openness and the step from a potentially adaptive reader to a graph | Reuse [Star.lean](../labs/boundary/Star.lean) once its graph hypotheses are proved. |
| [10 · 15.18](https://localsymmetry.github.io/hidden-information-book/study10.html#theorem-15-18) | Borsuk–Ulam on a product boundary and the exact open-image argument | Make the antipodal parametrization explicit. Keep the approximate obstruction, construction and zero-error case separate. |
| [10 · 15.19](https://localsymmetry.github.io/hidden-information-book/study10.html#theorem-15-19) | Invariance of domain at zero error. The finite-error case uses the odd-map obstruction in the [onto lemma](../labs/boundary/Cells.md) | Once surjectivity holds, subtract the two predictions at the same input to get the bound at every state. |

For 15.15, [Zheng’s `exists_fixedPoint_closedBall`](https://github.com/DINGCHUAN-ZHENG/SpernerBrouwer/blob/77683493231774aeae9103577fec93f107cf45f0/SpernerBrouwer.lean#L129) targets a finite-dimensional real normed space and a nonnegative radius on Lean 4.36.0. Other leads are [harfe’s Brouwer proof](https://github.com/harfe/fixed-point-theorems-lean4/blob/93a3eed3364281a9dbf9652bb52356a8db65057c/FixedPointTheorems/brouwer.lean#L31) on 4.35.0 and [vltanh’s convex version](https://github.com/vltanh/lean4-fixed-point/blob/5f650f00b1db63837a452696331a98ca886b94a8/FixedPoint/Brouwer/Convex.lean#L54) on 4.36.0-rc2. We inspected the three statements without compiling the external projects. Before using any of them, check the license, pin the revision, compile against the chosen toolchain, and audit dependencies and axioms.

## Reproduce the local checks

Tested on Linux with Lean 4.37.1 (`6be762c`) and Mathlib v4.37.1 (`58f6e1abecd1dd1ec62c854c5c1d0aa266502bcf`). The archive [build log](ActivationStructure_lean.log) is historical. The original file’s 26 named theorem statements cover particular steps. Counting those declarations would overstate coverage.

From the book root, with Git and elan available, use a fresh sibling checkout if you do not have this Mathlib revision.

```sh
git clone --depth 1 --branch v4.37.1 https://github.com/leanprover-community/mathlib4.git ../mathlib4
book_root="$PWD"
(
  cd ../mathlib4 || exit 1
  git rev-parse HEAD
  lake exe cache get $(awk '/^import Mathlib/{print $2}' "$book_root"/formal/*.lean | sort -u)
)
python3 -B formal/check.py --mathlib ../mathlib4 --list --review ../statement-review.md
python3 scripts/build_site.py
python3 scripts/assemble_book.py
python3 scripts/check_reader.py
```

Choose a fresh output path each time so you can keep previous annotations. The [review sheet generator](review.py) takes the printed words from the book and the types from Lean. Add `--statements` to print all public theorem types, including generated ones. If a coercion or implicit argument is unclear, use `set_option pp.all true in` before `#print` on that declaration.

[check.py](check.py) compiles the Lean sources under `formal/` and `labs/` in temporary modules. It inspects the dependencies of every declaration, including private helpers, with Lean’s `collectAxioms`. The permitted set is `propext`, `Classical.choice` and `Quot.sound`. Generated proof constants count separately. This check cannot judge whether a definition, assumption or quantifier agrees with the prose. That decision belongs to the author.
