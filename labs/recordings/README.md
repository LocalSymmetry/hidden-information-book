# Notes on the recorded experiments

These compact records accompany the examples in *Hidden Information*. The files under `labs/recordings/` keep aggregate counts and selected outputs. Run `python labs/recordings/check.py` from the repository root. No network, checkpoint or training is required. The checks reconstruct the reported comparisons from the supplied tables. They cannot independently establish which activations were edited.

## Qwen and the four-row problem

The drawer experiment follows the Qwen3-4B community experiment. The follow-up used frozen BF16 weights, revision `1cfa9a7208912126459214e8b04321603b3df60c`. A site is one post-gate coordinate immediately before the down projection at the last prompt position. The 66 coordinates come from layers 21 through 28. Attention, other positions and all later layers remained active.

The first 512 prompts comprise 64 related groups of eight. The ridge reader trained on one question format and was tested on the other, in both directions. The restricted subset retained both candidate letters. Donor transfer used every opposite-answer swap within each group. It required the donor letter to win over the full vocabulary. Recovery instead required the recipient's answer to win and the divergence from the ordinary next-token distribution to be at most 0.2 nats. The background is specified for each comparison.

In `qwen.json` the rows for the incoming layer-29 residual give the world number, coverable row count, maximum matching size and attainable count at chance. A separate guessing constraint applies in each world. The observer sees the recording and knows the answer pair. The receiver has additional information. The last three numbers for each intervention on new prompts are the familiar, new-letter and combined counts. The paired tables compare the fixed recording, on the left, with silence and with live computation. Each new format has related prompts. These are case studies on one model.

**A separate 512-prompt test.** The four columns under `token_test` give exact top token, trimmed top token, the highest of 26 letter masses after merging spellings, and the winner among 27 groups including all nonletters together. These are first-token counts. They differ from recovery at a KL threshold. The mark ␠ in `␠K` is a space. The self and live conditions differ in whether coordinate 138 is replayed or recomputed under suppression. See [the complete account of five samples](https://localsymmetry.github.io/hidden-information-book/feature-roles.html) and [the recorded lab](https://localsymmetry.github.io/hidden-information-book/labs/feature-role.html).

## Three finite commands

The proof in Chapter 15 requires three independent finite blocks and an explicit limit on message cardinality. Run `python labs/recordings/cube.py` to enumerate the 255 nonempty subsets of the binary cube. The output in `cube.json` counts compatible partitions under the necessary two-message condition. The check includes the two-command counterexample and a three-command example with one extra message. This is a small-case check of part of a paper argument.

## Glimmer before the sign

The delayed-sign experiment in Chapter 18 used `meta-models/Muse-Glimmer-1.5-30B`, revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, in BF16. Position and layer indices start at zero. The recipient expression, placeholder and third operand are processed before presenting the sign. The original pre-sign cache is cloned for the minus and plus suffixes. Four mixed demonstrations precede each test. The first clean pilot selected the wording for addition. The confirmation reused it. Direct answers must finish the first line with the final number. Greedy generation uses the full vocabulary and a budget of four tokens for three-digit direct answers. Worked answers require the entire equation.

Each of 24 fresh families contains three expressions and two third operands. The donor comes from the next expression and opposite operand in the family. The copied span ends before the donor's third operand. Other layers still retain the recipient expression. In `glimmer.json` each row lists the family, recipient terms and last operand, donor terms, then the two answers in minus, plus order for each named intervention. The original question has its own target. Every donor edit has the crossed target. “After cut” means the donor became available **before the sign**, after processing the last operand. “Before cut” leaves the consequences of processing that operand but restores the original expression cache.

For the three simultaneous comparisons, resample whole six-pair families with replacement 20,000 times using NumPy's default generator seeded with 3200191. Take percentiles at $0.025/3$ and $1-0.025/3$ for each difference. The recorded interval in the file is the comparison of V with K and V together. The four mean margins use the order native, K, V and joint. The discovery totals use clean direct, joint direct, V direct and joint worked, each out of 144. Token sequence agreement is a recorded aggregate. The paired numerical outputs can be compared directly.

The source digests identify the specific analysis outputs used to prepare these tables. The compact files omit model weights, raw activations and the full inference environment. These studies do not establish an autonomous correction or improvement on a benchmark.

## Ouro in four passes

[Open the notebook](https://localsymmetry.github.io/hidden-information-book/labs/loop-returns.html) or [start with Figure 18.3](https://localsymmetry.github.io/hidden-information-book/ch18.html#fig-signed_writes). The model is [ByteDance/Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1). Each pass runs all 24 blocks. The two answer tokens contain a leading space.

Run `python3 -B labs/recordings/check_ouro.py`. The script reads `ouro.json` and checks five calculations.

- Multiply each signed read by its response to a unit write at that position. Add across each row. The first row reverses the sign of its last token. The reset table describes a separate edit after normalization.
- Compare four complete runs on 32 groups of four. Each run supplies the final margins and the common full loss $-(\log P_A+\log P_B)/2$. The stepwise bound and the result with one key use the same runs.
- At each of 17 final strengths, reconstruct the mixture that preserves the share of A. The half-strength example still favors the wrong letter.
- Check the signs of all 160 intervals for the refitted loop against last only. On the 64 main groups, use the stored margins to count the forced choices of five methods. Each group repeats the four presentations with B printed first.
- From the aligned unedited margins, compute the geometric means before using the answer key. Check which common choices could change while protecting both orientations. The test uses 32 fitting groups and 64 main groups.
- Apply a hypothetical retention ratio to the clean A/B mass. The sum of the geometric means gives the minimum retention for any common choice to meet both loss bounds. At 95% retention only 25 versus 36 survives among the 64 main pairs. See [Figure 18.5](https://localsymmetry.github.io/hidden-information-book/ch18.html#fig-mass_room).

The compact record uses midpoints for the plots. The [public research record](https://github.com/LocalSymmetry/gnomon-public/tree/main/results/loop-composition) includes `code/book_export.py`, integer bounds for the whole final interval and a CPU replay that fits the controller from endpoint probabilities. The checks start with recorded measurements. The 512 views share 64 underlying questions.
