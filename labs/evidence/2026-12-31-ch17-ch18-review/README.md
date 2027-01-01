# Hidden Information: Chapter 17–18 review evidence

**Evidence audit: 31 December 2026.** [Chapter 17](https://localsymmetry.github.io/hidden-information-book/ch17.html) · [Chapter 18](https://localsymmetry.github.io/hidden-information-book/ch18.html)

This supplements the published book, not a replacement for the original experiments or a new model run. The original local records were opened, hashed and replayed at the level of their saved values. The extracts contain recorded values with source filenames and SHA-256s. They omit model weights, benchmark question text and machine-specific paths. Do not interpret them as independent fresh inference.

## Chapter 17 — absolute MMLU-Pro scores, pass rule and the 5.09% figure

[Recorded evidence extract](chapter17-extract.json): 12 models, 500 rows of correctness and answer margins per model, nine saved comparison records, each with source hash. All 9 paired comparisons reproduced from the saved flags in their original order; the first seven book table comparisons are included. This is a fixed 500-item sample, not a full MMLU-Pro leaderboard result. The archived evaluator scores the answer with the highest queried candidate letter log probability; the **correct answer's** log probability minus the best incorrect candidate log probability is the signed margin, not generally the winning score minus the runner-up.

| Candidate | Reference | Candidate correct/500 | Reference correct/500 | Both correct | Fixes | Harms | Both wrong | KL improvement (%) | Tail improvement (%) | Observed VRAM change (%) | Implemented gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| IQ2_XS (E) | L_IQ2_XS | 82 (16.4%) | 49 (9.8%) | 33 | 49 | 16 | 402 | 24.998 | 12.614 | -0.04 | Pass |
| IQ2_XXS (E) | L_IQ2_XXS | 73 (14.6%) | 51 (10.2%) | 30 | 43 | 21 | 406 | 37.962 | 26.543 | 0.00 | Pass |
| IQ2_XXS (E) | U_UD_IQ2_XXS | 73 (14.6%) | 57 (11.4%) | 18 | 55 | 39 | 388 | 40.109 | 29.784 | 1.83 | Pass |
| IQ3_XXS (E) | L_IQ3_XXS | 107 (21.4%) | 125 (25%) | 77 | 30 | 48 | 345 | 25.104 | 19.652 | 0.00 | Fail |
| IQ3_XXS (E) | U_UD_IQ3_XXS | 107 (21.4%) | 101 (20.2%) | 78 | 29 | 23 | 370 | 30.826 | 25.779 | 1.05 | Pass |
| Q4_K_M (E) | L_Q4_K_M | 130 (26%) | 111 (22.2%) | 105 | 25 | 6 | 364 | 21.467 | 18.323 | -0.05 | Pass |
| Q4_K_M (E) | U_UD_Q4_K_XL | 130 (26%) | 125 (25%) | 112 | 18 | 13 | 357 | 16.008 | 15.535 | -1.31 | Pass |
| RD_at_L_IQ2_XS | IQ2_XS (E) | 76 (15.2%) | 82 (16.4%) | 35 | 41 | 47 | 377 | -9.155 | -5.884 | 1.49 | Fail |
| RD_at_L_IQ2_XS | L_IQ2_XS | 76 (15.2%) | 49 (9.8%) | 19 | 57 | 30 | 394 | 18.131 | 7.472 | 1.45 | Pass |


### Preregistration versus implementation

The archived preregistration `PREREGISTRATION_GNOMON_V2_HQ_4B.md`, SHA-256 `4fac6ade35432c951c7f513861940067343cafdd646a541a6785d109f47811ca`, specifies for the matched-byte Rung 2 encoder:
- Same per-tensor GGML map and exact serialized bytes; T consists of 100,000 scored positions (five domains, 20 independent sequences per domain, 1,000 positions per sequence).
- At least 5.0% mean KL reduction **and** at least 5.0% CVaR95 improvement; both 95% paired sequence-bootstrap intervals strictly positive (10,000 resamples).
- WT103 test perplexity relative increase at most 0.30%; MMLU-Pro accuracy change at least −0.50 percentage points; mean answer margin change at least −0.030 nats; worst domain KL regression at most 5.0%; TG128 ratio at least 0.97, PP512 at least 0.95; peak VRAM increase at most 2%.
- Rung 3 allocation has its own rule: strictly lower mean KL and CVaR95 than both byte-budget comparators (L and U at their respective budgets), all universal guardrails. Different-byte U comparisons in the chapter are distinct from the matched-byte Rung 2 rule.

The archived `eval_v2_suite.py` (SHA-256 `b1201712b0af25bf3383d571b0a9a2cf756f9553ab596be36de563982f13f974`, compare at lines 301–324) implements an external guardrail Boolean using perplexity, accuracy, mean margin, worst domain KL, TG128 and PP512. It **does not** include VRAM, mean or tail intervals in this Boolean. The saved `vram_mib` is one nvidia-smi observation after server startup, not a measured peak. Every observed VRAM delta in the table is below 2%, but peak qualification remains unverified. The published stock passes for IQ2_XXS, IQ2_XS and Q4_K_M also satisfy the recorded mean/tail thresholds, confidence interval bounds and implemented guardrails. IQ3_XXS vs L fails despite improved mean/tail KL. Describe these as recorded external-guardrail decisions, not full independent certification.

### The exact 5.09% calculation

The source `COMPARE_GnomonV21_RD_at_L_IQ2_XS_vs_GnomonV21_IQ2_XS_encE_woodbury_r32.json` (SHA-256 `d27cbfed1f101181aac683eb31d2ac53f775a9f57c24a92ce588a2e4bf2eb373`) records the same 1,348,143,104 bytes on both sides.

- Uniform encoder WT103 PPL 19.3837; RD PPL 18.3968. Relative change: `100*(18.3968/19.3837-1)` ≈ −5.091%. **Perplexity improved by 5.09%, not KL or accuracy.**
- Held-out mean KL 0.4578100162 → 0.4997212937 (+9.155% worse); CVaR95 3.7136626332 → 3.9321657567 (+5.884% worse). Accuracy 82/500 → 76/500 (−1.2 pp; 41 fixes, 47 harms), signed mean answer margin −4.14726 nats change. External guardrails fail.

The source file with the uniform PPL is `GnomonV21_IQ2_XS_encE_woodbury_r32_EXT.json` (SHA-256 `e4faca42c5e9d16e61986e50323cd68878490c7ce652fb494210854bb0626764`), and RD is `GnomonV21_RD_at_L_IQ2_XS_EXT.json` (SHA-256 `e9fd0de588acdbff7a2cd1b9f24cdd6f883123a5ce2d054b8e065170a1616e34`). Sample manifest `mmlu_pro_500.json` SHA-256 `fefada31e5e1adbcc8b707ddcf8eba2a0925f490ba1da7d386f3c871f8569ee1`; no question text is reproduced here. Saved correctness flags/margins are not selected raw answer letters.

## Chapter 18 — B3 and sample size

[Recorded evidence extract](chapter18-extract.json) preserves the aggregate source fields. Each of the three evaluation splits has 256 items, with 512 training examples and 240 steps. The 768 evaluation entries across the three splits should not be treated as pooled independent replicates without checking the sampling design.

| Split | G3 T4 correct | B3 correct | Both correct | G3 only | B3 only | Neither | Exact one-sided paired p |
|---|---:|---:|---:|---:|---:|---:|---:|
| ID | 54/256 | 39/256 | 18 | 36 | 21 | 181 | 0.03136834018 |
| ShiftDepth | 60/256 | 31/256 | 17 | 43 | 14 | 182 | 0.0000769445112 |
| ShiftFmt | 54/256 | 25/256 | 15 | 39 | 10 | 192 | 0.0000192295585 |

The exact one-sided p values were independently recomputed as the upper binomial tail on discordant pairs, conditional on the number of discordants. The model comparison is G3 versus B3, not a direct test against chance. The architecture parameter counts are 1,728,503 for G3 and 1,730,560 for B3 (0.119% difference); use *approximately parameter matched*.

**Raw B3 answers were not retained in the original result or local execution log.** The original runner `run_stage2_v2_s5_swaps.py` (SHA-256 `2286832a939b3fe0576214cd01f3cb0c9c3cc8ce33613a3165f03a7bd5ac79a5`) stores flags and NLLs only in memory and strips them before serialization. No per-item predictions or checkpoint were identified. The source aggregate `results_stage2_qwen3_4b_v2_s5.json` SHA-256 `1ceb8b8a7062fb50954882d813b417d93ea94e363cab1d0b53ef17e199f59081` is the basis of this table. It retains sufficient statistics for the paired test, not row-level answers. The original evaluated inputs can be regenerated using the saved seed and split construction, but a rerun is a new observation, not recovered historical outputs.

**Important reference correction:** uniform guessing among nine evaluator digit candidates gives 1/9; uniform among the five active register values gives 1/5; all three evaluation splits enforce the changed-target condition so an informed uniform guess excluding the initial queried register value gives 1/4. G3 T4's 21.1–23.4% is below this simple informed 25% reference. The paired improvements over B3 remain as recorded; they do not establish learned permutation composition or that the recurrent path improves performance. G1 T4 actually achieved 25.8%, 25.8%, 27.0%; G3 T2 ID 22.7% and G3 no-side T4 ID 23.4% versus G3 T4 21.1%. The favorable G3>B3 comparison and these negative controls should remain together.

## Outstanding runs — clarified 31 December 2026

The reviewer specified a two-factor ablation of the attention-key intervention. PA-AM SwiGLU and V–O gauge were rejected on validation; they are **not** the requested runs.

### Archived reference identity (confirmed)

The 0.55493 validation value is the **stock** `L_IQ2_XS`, not the first encoder's keys.

| Archived model | V mean KL | V short KL | V long KL |
|---|---:|---:|---:|
| Stock L_IQ2_XS | 0.5549253651679575 | 0.5724631839765532 | 0.53740253411808 |
| Stock, both changes on keys only | 0.4667011902122987 | 0.5112705847560718 | 0.42216988451748266 |

Both records specify 1,348,143,104 active weight bytes, split V, 16,375 scored positions (8 short sequences and 1 long sequence). The first encoder's key-only result on full V was absent from this historical record.

Sources, directly read from the archived JSON:
- `L_IQ2_XS_V.json`, SHA-256 `fd4e81bd46b503fd11e07f05e23d87669e987e6a6552ab9e0b734b57fa4ccbc3`.
- `_diag_sink_k_only_V.json`, SHA-256 `fc6304c1dc3da61bccc26bfeaa1d65fa1f39ba924691934463c42ca125c9273d`.
- Preregistration section 4, source hash above, also identifies the stock and surgical references.

### Requested experiment and follow-up

**[The completed key-only comparisons](../2026-12-31-ch17-keys/README.md)** include the extra damping control, both requested runs, a replay of the archived encoders and a separate validation sample. The original request below is preserved for provenance. The weight called “body” in the request actually covers **all** original calibration positions. The start and early-prefix terms come from the same tokens after resetting context every 512 tokens.

Keep Qwen3-4B, IQ2_XS, calibration tokens, solver, damping, quantization map, and every non-key tensor fixed to the original surgical run. Only `attn_k` tensors may change.

| Cell | Calibration token weights | Off-diagonal shrinkage |
|---|---|---|
| Original keys | Original | None |
| A: reweight only | Body 0.65, start 0.25, early prefix 0.10 (trace-normalized) | None |
| B: shrinkage only | Original | 20% |
| Combined keys | Body 0.65, start 0.25, early prefix 0.10 (trace-normalized) | 20% |

**Damping provenance caveat.** The original encoder's saved metadata specifies `alpha = 0.01` (`GnomonV2_IQ2_XS_encE_woodbury_r32_meta.json`, SHA-256 `61f0c3a2f52c3a08916b013088dd54d52b2720ff63d315e83f7a02a6cb56af10`), whereas the v2.1 encoder specifies `alpha = 0.05` (`GnomonV21_IQ2_XS_encE_woodbury_r32_meta.json`, SHA-256 `4b04ec34b9b41886623abb7f880fa45929f06fd44b64f756592bc5fd4293f091`). Both specify E, Woodbury rank 32, and the same active bytes. Verify the actual damping of the surgical combined-keys run; if it is 0.05 as documented in the preregistration, the archived original keys are a historical control, not a pure damping-matched factorial cell. Conditional comparisons to the combined cell can isolate one factor at a time when damping is held fixed. Estimating full factorial main effects and interaction would additionally require the no-reweighting/no-shrinkage cell at the same damping. Keep the original control and label that extra cell separately if run.

Evaluate all four cells on the same V (not T), preserving per-sequence mean KL and paired intervals, plus a matched position-zero key-error measurement. Compare with the recorded combined-keys control before attributing effects. Use the same aggregation across cells; only nine sequences are available, so intervals measure limited validation-sequence uncertainty. Record any failure to match original solver or byte provenance, and do not treat a new run as an original historical observation.

The historical records establish the reference labels. The follow-up reports the new ablation measurements separately.

Additional review evidence: [MMLU scoring audit](mmlu-scoring-audit.md) and [Chapter 18 order-blind baseline](order-blind-baseline.md).
