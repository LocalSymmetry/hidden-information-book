# Chapter 17 · What changed when we replaced just the keys?

**31 December 2026 · Qwen3-4B · IQ2_XS.** We ran the two missing comparisons, a matched damping control and both reference encoders on the local RTX 3060. Lower KL means the student better matches the teacher’s next-token distribution.

**Giving starts and early prefixes extra weight produced the largest improvement.** On the original validation set, weighting alone reduced KL from 0.66402 to 0.47247 at fixed damping. Shrinkage alone lowered it to 0.54361. Each change improved all nine sequences on its own. Adding shrinkage after weighting improved four and worsened five, for a pooled change of −0.00251. The interaction was positive on every sequence. The two improvements overlap.

On the 13 additional texts, weighting alone and shrinkage alone each beat the matched damping control on all 13. A and combined also beat stock on every text in both samples. Adding shrinkage to A helped six of the 13 new texts. Combined narrowly won the pooled comparison, while A won the equal-sequence comparison. Both paired ranges for the extra effect of shrinkage include zero. We would retain the mixture and report the shrinkage comparison as unresolved.

For a test of **position zero specifically**, hold the 64 context resets fixed and vary the start and early-prefix terms separately. The present results support the mixture as a package.

The position-zero probe supports a more specific observation. Weighting reduced relative key error from 0.370 to 0.022. Shrinkage alone reduced it to 0.281. The latter is still worse than stock (0.224) even though B has lower pooled KL than stock. The probe by itself cannot explain every change in KL.

## Which historical figures carry over?

| Check | Earlier record | This run |
|---|---:|---:|
| Stock, full V | 0.5549253651679575 | 0.5549253651679575 |
| Original keys, short change vs stock | +26.52% | +26.52% |
| Combined keys, short change vs stock | −10.69% | −9.86% |
| Combined keys, full V | 0.4667011902 | 0.4699581834 |

The two combined values come from **different experiments**. The first diagnostic log predates the archived v2.1 calibration matrices and full encoder file. We recovered its scores but could not verify the exact key bytes or the damping of that one-off run. The later full encoder specifies 0.05. We regenerated its keys and the original encoder’s keys at 0.01. All 36 key payloads matched each archived donor byte for byte. The matched table uses the **new** combined measurement, a 15.31% decrease from stock on V. Keep the earlier 15.90% decrease as a separate historical observation. The available records do not establish what caused the discrepancy.

## Original validation V

| Keys | Start and prefix mixture | Shrinkage | α | Short KL | Long KL | Pooled KL | vs stock | Equal sequence KL |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Stock | – | – | – | 0.572463 | 0.537403 | 0.554925 | +0.00% | 0.568568 |
| Original | No | No | 0.01 | 0.724298 | 0.652147 | 0.688207 | +24.02% | 0.716281 |
| Control | No | No | 0.05 | 0.684415 | 0.643646 | 0.664022 | +19.66% | 0.679885 |
| A | Yes | No | 0.05 | 0.516229 | 0.428744 | 0.472468 | -14.86% | 0.506508 |
| B | No | 20% | 0.05 | 0.571243 | 0.516010 | 0.543615 | -2.04% | 0.565106 |
| Combined | Yes | 20% | 0.05 | 0.516031 | 0.423925 | 0.469958 | -15.31% | 0.505797 |

## Supplementary validation

| Keys | Start and prefix mixture | Shrinkage | α | Short KL | Long KL | Pooled KL | vs stock | Equal sequence KL |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Stock | – | – | – | 0.570174 | 0.651788 | 0.627799 | +0.00% | 0.589008 |
| Original | No | No | 0.01 | 0.703172 | 0.840980 | 0.800473 | +27.50% | 0.734974 |
| Control | No | No | 0.05 | 0.674374 | 0.832414 | 0.785959 | +25.19% | 0.710845 |
| A | Yes | No | 0.05 | 0.511381 | 0.526459 | 0.522027 | -16.85% | 0.514861 |
| B | No | 20% | 0.05 | 0.571019 | 0.643024 | 0.621859 | -0.95% | 0.587635 |
| Combined | Yes | 20% | 0.05 | 0.513114 | 0.524006 | 0.520804 | -17.04% | 0.515628 |

## Paired differences

All differences are in nats per position. A negative sign favors the new setting. Counts show the number of sequences with a lower KL, or a negative interaction. Brackets give paired resampling ranges under the length-stratified scheme below.

| Change | V | Count | Supplement | Count |
|---|---:|---:|---:|---:|
| Damping alone (control − original) | -0.02419 [-0.03485, -0.01524] | 8/9 | -0.01451 [-0.02796, -0.00391] | 11/13 |
| Weighting without shrinkage (A − control) | -0.19155 [-0.21620, -0.16617] | 9/9 | -0.26393 [-0.30793, -0.23090] | 13/13 |
| Weighting with shrinkage (combined − B) | -0.07366 [-0.08506, -0.06353] | 9/9 | -0.10105 [-0.11393, -0.08531] | 13/13 |
| Shrinkage without weighting (B − control) | -0.12041 [-0.13758, -0.10110] | 9/9 | -0.16410 [-0.19593, -0.13922] | 13/13 |
| Shrinkage with weighting (combined − A) | -0.00251 [-0.00545, +0.00081] | 4/9 | -0.00122 [-0.00605, +0.00285] | 6/13 |
| Interaction | +0.11790 [+0.10050, +0.13454] | 0/9 | +0.16288 [+0.13919, +0.19681] | 0/13 |
| Combined − stock | -0.08497 [-0.09742, -0.07424] | 9/9 | -0.10699 [-0.11862, -0.09416] | 13/13 |
| Combined − original | -0.21825 [-0.25011, -0.18722] | 9/9 | -0.27967 [-0.33545, -0.24111] | 13/13 |

## Keys at position zero

The probe passes each first token of the original nine sequences through the BF16 teacher. All candidates see the same teacher input at each layer. Relative error is the Euclidean norm of the difference divided by the teacher key norm before key normalization. Cosine similarity is averaged over the eight heads after applying the teacher’s key RMSNorm to both vectors. Both summaries average over 36 layers and nine sequences. This isolates the projection at a fixed input. It does not measure downstream attention or accumulated errors.

| Keys | Relative error ↓ | Cosine ↑ |
|---|---:|---:|
| stock | 0.224000 | 0.961539 |
| original | 0.374721 | 0.903464 |
| control | 0.370121 | 0.905856 |
| A | 0.022055 | 0.999296 |
| B | 0.280807 | 0.946465 |
| combined | 0.022577 | 0.999212 |

For comparison with the Chapter 17 example, restricting this probe to layers 32–35 gives starting-key cosines of 0.9696 for stock, 0.8809 for original and 0.9998 for A. The old log gives 0.982 and 0.849 for stock and original. The new probe agrees on the direction of the damage but does not reproduce those exact magnitudes. Keep the two measurements distinct.

## What changed

All cells use the same stock `L_IQ2_XS` GGUF file, Qwen/Qwen3-4B checkpoint, calibration data, tensor formats and 1,348,143,104 active weight bytes. The stock row retains every tensor. In each other row the only permitted differences are 36 `blk.L.attn_k.weight` payloads (757,760 bytes per layer). The runner compares every byte outside these spans against stock, including the header and padding. The second validation uses the same whole-file hashes as the first.

The original calibration matrix $H$ uses **all 32,768 positions** from 12 sequences of length 2,048 and one of length 8,192, including their starts. The weighting intervention slices those same tokens into 64 consecutive chunks of length 512 and recomputes activations with context reset. It forms $H_0$ from 64 starts and $H_e$ from the 192 positions numbered 1 to 3. With $\tau=\mathrm{tr}(H)$ the mixed matrix is

$$
M=0.65H+0.25\frac{\tau}{\mathrm{tr}(H_0)}H_0
       +0.10\frac{\tau}{\mathrm{tr}(H_e)}H_e.
$$

These are overlapping measurements. The weights measure trace shares. The experiment cannot distinguish a benefit of position zero from the early prefix or the context reset. Use the label **start and prefix mixture** for this column in Chapter 17.

For $G=H$ or $M$, shrinkage replaces $G$ by $0.8G+0.2\operatorname{diag}(G)$. The encoder uses a block size of 256 and rank-32 Nyström approximation with Woodbury updates, taking the first 32 columns of the stored 64-column Gaussian sketch (seed 1001). Damping adds $\lambda I$ to each diagonal residual block, where $\lambda=\alpha\,\mathrm{tr}(G)/2560$. Both mixing and shrinkage preserve trace up to floating-point rounding. The audit regenerated the two endpoint block matrices and sketched products and required exact equality with the saved tensors before encoding each layer.

Write $K_{00}, K_{10}, K_{01}, K_{11}$ for the pooled mean KL of control, A, B and combined, all with $\alpha=0.05$. The interaction is

$$
(K_{11}-K_{01})-(K_{10}-K_{00}).
$$

A negative number means that weighting helps more, or hurts less, under shrinkage. The damping comparison is $K_{00}$ minus the original value at $\alpha=0.01$. It only measures damping with neither intervention active. This design leaves interactions involving damping unidentified.

## Evaluation and limitations

- The metric is forward KL from the BF16 teacher to the student over the full vocabulary, in nats per next-token position. The b13494 GGML library dequantizes tensor weights, the local PyTorch runner streams BF16 layers, and the scorer uses FP32 log probabilities and a float64 mean. Short microbatches have at most four sequences, long ones have one.
- The original `V` contains eight 1,024-token sequences and one 8,192-token scientific paper. The long paper supplies 8,191 of 16,375 positions (50.02%). The supplementary validation contains ten 1,024-token sequences and three 8,192-token papers, with 34,803 positions in total. The three long papers supply 70.61% of the positions. Report both length strata and the equal-sequence mean alongside pooled KL.
- The supplementary selection was frozen before scoring. Within the same archived corpus snapshot, first exclude the two scientific papers reserved by the original builder. In every domain skip the first 35 remaining documents. The builder used at most 27 sequences in any domain plus at most eight extra documents across all domains from stitching (16, 8, 10 and 104 source documents for 13, 8, 9 and 100 sequences). The pool has no duplicate full-document hashes. Select unused eligible texts in ascending SHA-256 order, taking three scientific papers first, then two texts each from prose, science, math, code and multilingual. Use the first tokens of each text. This rules out exact source reuse under the recorded split construction. It cannot rule out similar passages, and the extra sample comes from the same collections.
- The paired ranges resample whole sequences within each length stratum, using the same draws for all cells. They are descriptive 2.5th and 97.5th percentiles from 20,000 draws (NumPy seed 1718). The long paper in `V` stays fixed in every draw. Even three long papers give limited information about variation across long documents.
- No access to held-out `T` was needed. The new measurements do not establish changes in accuracy, generation quality or MMLU-Pro scores.

## Recounting the results

From this folder, run `python check.py` with NumPy installed. It reproduces the table, paired contrasts, endpoint hash comparisons and position-zero summaries from [results.json](results.json). Sequence order is short then long, using the domain list in [provenance.json](provenance.json) for `V` and the arrays in [fresh_plan.json](fresh_plan.json) for the supplement. To check selection with the archived pool, run `python verify_selection.py raw_5domain_docs.json tokenizer.json` with NumPy and tokenizers installed.

The source pool was assembled from Wikimedia Wikipedia (20231101 English, French, German, Spanish and Chinese), ccdv/arxiv-summarization (section), meta-math/MetaMathQA and iamtarun/python_code_instructions_18k_alpaca. The [original review](../2026-12-31-ch17-ch18-review/README.md) records the earlier measurements and their provenance. The receipt identifies the model revision, software, encoder, inputs and checksums. The numerical recount runs without model weights. Repeating inference requires the original Gnomon encoder, GGUFs, cached matrices, tokenizer, teacher weights and corpus. No model weights or dataset text are distributed here.
