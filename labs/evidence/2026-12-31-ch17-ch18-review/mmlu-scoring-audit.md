# Chapter 17: decision-boundary audit

**31 December 2026.** CPU-only audit of the original archived evaluator and the [12 external records](chapter17-extract.json). No model was run, and no preregistered result was replaced.

## What the evaluator measured

The original `eval_v2_suite.py` (SHA-256 `b1201712b0af25bf3383d571b0a9a2cf756f9553ab596be36de563982f13f974`), lines 197–222, used one-token completion at temperature 0 with 64 requested top log probabilities. It restricted the decision to the valid answer letters, A through the last option. The score for each letter was initialized to −30 nats. A returned token, after stripping whitespace, updated a valid single-letter score by taking the maximum of the current score and its returned log probability. Missing letters and scores below −30 therefore shared the same floor. Python's maximum over the ordered valid letters selected the first tied maximum. The signed correct-answer margin was the correct letter's score minus the largest incorrect letter's score; the margin was rounded to six decimal places *after* the correctness flag was computed.

Consequently, a recorded zero margin can arise from the floor, an actual tie, or rounding. It is not evidence that the full model distribution assigned equal probabilities to those answers. The individual top-log-probability responses and selected letters were not retained in the external JSON; neither the missing-score mask nor the full-score tie multiplicity can be recovered exactly.

## Archived observations

Across 6,000 rows, every one of the 5,798 nonzero recorded margins agreed in sign with the correctness flag. The 202 zero recorded margins occurred in L IQ2_XXS (164; 14 correct), U IQ2_XXS (37; 6 correct), and L IQ2_XS (1; incorrect). A read-only check against the local 500-item input manifest found that on all 202 rows the recorded flag matched the correctness of a constant first-letter prediction. Categories matched in order. This is consistent with the floor/tie behavior, but it does not identify the actual historical score vector or prediction on any individual incorrect row.

## Paired sensitivity

The table partitions the same 500 archived items by whether the **reference** has a zero recorded margin. A fix means reference incorrect and encoder correct; a harm is the reverse.

| IQ2_XXS encoder compared with | Reference margin | n | Reference correct | Encoder correct | Fixes | Harms | Net change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L | Zero | 164 | 14 | 21 | 19 | 12 | +7 |
| L | Nonzero | 336 | 37 | 52 | 24 | 9 | +15 |
| U | Zero | 37 | 6 | 3 | 2 | 5 | −3 |
| U | Nonzero | 463 | 51 | 70 | 53 | 34 | +19 |

The encoder's original full-sample improvements are not confined to zero recorded margins. On the reference-defined nonzero subsets, the descriptive changes are +4.46 and +4.10 percentage points, respectively. These are post-hoc subsets defined by reference outcomes. They are not independent test sets, new primary scores, or replacements for the original guardrails. The full-sample results remain 73/500 versus 51/500 and 57/500.

Neither side of the RD-versus-uniform IQ2_XS comparison or the IQ3_XXS encoder-versus-L comparison has a zero recorded margin. Their negative findings remain intact under this diagnostic.

## Next validation

Report these scores as accuracy under the recorded single-token, floored-letter harness, not directly comparable to an unrestricted MMLU-Pro leaderboard. For a future matched rerun, preserve the exact request/response scorer version, unrounded valid-letter scores, chosen letter, missing-score mask and tie multiplicity (or compute all valid-letter scores explicitly). Freeze that protocol before evaluation and retain the old protocol as a separate reproducibility control. Do not silently change historical figures, reuse held-out data for tuning, or infer a passing peak-VRAM guard from this audit.
