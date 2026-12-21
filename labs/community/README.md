# Can the same neurons explain and move an answer?

[Chapter 14](https://localsymmetry.github.io/hidden-information-book/ch14.html#can-the-same-neurons-explain-and-move-an-answer) · [Mathematical example](Transfer.md) · [Confirmation results](matched.json) · [Exact span replays](replay.json)

**What survived.** On 1,536 new 64-token excerpts, both of our refinements passed on six prompts, the adapted original on four. All three had exactly the same eligible prompt and group pairs. The original alone passed a twelve-layer test. A two-prompt difference fails our declared improvement threshold. All three scored zero on the same study restricted to the paper's resolution grid and the code's two-hit screen.

**What surprised us.** We went back to the two structured copying prompts on which a community passed. In all nine qualifying intervals, swapping the exact surviving units for another prompt's values left the original answer on top. These intervals overlap. There are only two recipient examples.

The comparison uses one local Qwen3-4B checkpoint. We adapted the tests of [Shilov, Fel, Haklay, Bushnaq and Lewis](https://static.goodfire.ai/neuron-communities/neuron-communities-paper.pdf) and their [released implementation](https://github.com/goodfire-ai/neuron-communities/tree/f0fc9db972992ac00598812f998c5ce26ff9f4db). They used Llama-3.1-8B with ten million discovery prompts plus curated samples and ten million test prompts. Their Figure 4 reports 10.3%, 8.7% and 3.3% coverage at one, four and twelve layers. Comparing our percentages directly with theirs would confound checkpoint, data, discovery power and layer range. We did not run the original Llama checkpoint. Nothing here measures semantic purity or supports a claim of beating Goodfire.

## 1. A prompt that passed

Entry row 479 presents O and M, and asks for the second entry. The model chooses M. The donor presents H and N, and asks for the first entry. It chooses H. Our frozen community c0 had a passing interval containing 66 coordinates across Qwen layers 21 to 28 inclusive. All neuron edits act on the last prompt token.

| Intervention in those layers | KL from the clean output, nats | What it tests |
|---|---:|---|
| Remove just the 66 members | 1.1394 | Removing the members matters |
| Retain just the members, letting them compute | 0.0192 | The surviving computation preserves the distribution |
| Silence all MLP coordinates | 9.3174 | The layer set matters |
| Silence the others, replay the recipient's recorded values | 1.0315 | A fixed recording loses the original top token |
| Leave the others active, write the donor's recorded values | 0.00061 | The answer stays M |

The first three rows are the community tests. Our last two ask different questions. In particular, later members can take new values when upstream neighbors are silent. This example establishes that allowing the members to recompute affected the output. It does not identify what they recomputed or which backup paths are present.

**Exploratory follow-up.** We specified [the replay](REPLAY.md) after observing which copying intervals passed. All nine original community intervals passed again, four on row 413 and five on row 479. A live write of the key donor, table donor or combined donor retained the old answer in every case. When just the members survived and we clamped their own clean values, three of nine exceeded the 0.2 threshold and two changed the top choice. Across twelve additional passing intervals in our pooled set, live combined edits also yielded zero transfers and two self-clamps exceeded 0.2. Maximum discrepancy between repeated KL checks was under 0.000001 nat. Both replay predictions held. [Why the distinction can be exact](Transfer.md).

## 2. A fairer comparison on prose

**Fixed data and model.** [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c), BF16 with SDPA. [WikiText-103-raw-v1](https://huggingface.co/datasets/Salesforce/wikitext) from [Merity and colleagues](https://arxiv.org/abs/1609.07843). We used 41 articles for 1,536 discovery windows and 16 articles for 512 exploratory windows, both from the corpus test partition. A separate 50 articles from its validation partition supplied 1,536 confirmation windows. We removed overlaps of 12 consecutive tokens across sampled windows. No chat wrapper on prose. The task concerns the model's own next-token prediction. Corpus split names do not imply a test of language modeling quality or absence from pretraining.

**Discovery.** At the final position, score each post-gating MLP coordinate by the absolute value of its activation times the derivative of log probability of the clean top token. Keep five per layer across layers 20 through 33, zero-based. For within- and between-layer pairs, compare co-occurrences to 20 [Curveball](https://www.nature.com/articles/ncomms5114) randomizations with 20 sweeps each. Retain counts of five or more with z at least eight. [graph.py](graph.py) gives the exact variance floor, layer tiling and our implementation of [Leiden clustering](https://arxiv.org/abs/1810.08473) with the Constant Potts Model (CPM). The local implementation uses its own random stream and tie handling. There is no claim of bitwise identity to the release. We reserved coordinates present in at least 95% of discovery prompts as hubs. None qualified. Goodfire used 17 fixed Llama hubs.

**Two candidate lists.** The six paper resolutions were 32, 64, 128, 256, 512 and 1,024. At this small scale only 32 produced eligible communities, seven on prose and 17 on copying. The prose groups contained only two or three neurons. Separately, we searched the release's powers of two from 0.25 through 4,096, ordered groups by discovery assignments, then summed attribution and coordinate order, and kept the first twelve. Group sizes were capped at 128. No fitting to the final windows.

**What we changed.** For each group, take discovery prompts with at least two of its members in their attributed sets. Among their top-five coordinates, accumulate positive activation times gradient with negative contributions set to zero (signed), or accumulate absolute contributions (absolute). Choose the original number of members within each original layer, breaking ties for original members then smaller ID. These are two conditional changes to a shared discovery result. Each expanded list has 12 distinct groups and 846 total memberships. There are 387, 316 and 320 distinct coordinates after allowing overlap in original, signed and absolute lists respectively.

**What counts.** First screen for two hits per prompt and group, as in the [release configuration](https://github.com/goodfire-ai/neuron-communities/blob/f0fc9db972992ac00598812f998c5ce26ff9f4db/neuron_communities/config.py). Whole-group removal must give at least 0.7 nats. For each survivor, check every contiguous interval of its ordered member layers. Layers without members stay live. Within an interval require removal KL at least 0.7, keeping only members plus hubs KL at most 0.2, and keeping just hubs KL at least 0.7. Every divergence is clean to edited over the full vocabulary. Count each prompt once at each width if at least one group passes at that width or greater. Width counts member layers. Different groups cannot be added together. All prompts stay in the denominator.

### Confirmation on 50 other articles

The primary question in [CONFIRM.md](CONFIRM.md) used the common set of eligible prompt and original-group-index pairs across the three methods. The 2,542 pairs covered 619 of 1,536 prompts. All methods did the same number of initial tests on this set. Passing whole-group removal triggers more work, so elapsed times and interval counts differ.

| Expanded list, same eligible pairs | Necessary on any group | Intervals evaluated | ≥1 layer | ≥4 layers | ≥12 layers | Full member span |
|---|---:|---:|---:|---:|---:|---:|
| Original CPM | 10 | 1,155 | 4 | 3 | 1 | 1 |
| Signed reselection | 15 | 2,643 | 6 | 4 | 0 | 0 |
| Absolute reselection | 10 | 2,063 | 6 | 4 | 0 | 0 |

| At least one layer | Shared passes | Left alone | Right alone | Difference in percentage points | Descriptive 95% interval |
|---|---:|---:|---:|---:|---|
| Signed vs original | 3 | 3 | 1 | +0.130 | 0.000 to +0.322 |
| Absolute vs original | 2 | 4 | 2 | +0.130 | −0.127 to +0.384 |
| Absolute vs signed | 5 | 1 | 1 | 0.000 | −0.194 to +0.190 |

We resampled articles jointly 20,000 times, recalculating the difference per prompt. These percentile intervals describe a sparse sample and are conditional on the discovered groups. There is no allowance for model or discovery variation. All four directional predictions held. The separate decision rule required simultaneous lower bounds above one percentage point against both alternatives. Even the point differences fall short.

### Why the screen matters

With each method's own eligible pairs the counts change substantially.

| Expanded list, own eligible pairs | Pairs | Prompts screened in | ≥1 layer | ≥4 layers | ≥12 layers |
|---|---:|---:|---:|---:|---:|
| Original CPM | 2,651 | 649 | 4 | 3 | 1 |
| Signed reselection | 9,817 | 1,174 | 13 | 9 | 0 |
| Absolute reselection | 10,683 | 1,179 | 10 | 7 | 0 |

Of the signed method's nine extra net passes, seven disappear when restricting both methods to the same three-way intersection. The own-screen counts measure the whole procedure. The common screen compares what each does on opportunities all would attempt. This intersection depends on all three methods, so it also changes the population being studied.

The initial 512 exploratory windows gave 4, 5 and 6 passes for the original, signed and absolute groups, including on the 894 shared pairs. Predictions N1 and N2 respectively failed and held. Our later prediction that the signed lead would disappear on shared pairs failed. A different diagnostic thinned each method's candidate list uniformly to the smaller per-group trial count in each pairwise comparison. Expected distinct coverage became 4 vs 2.53 or 4 vs 1.96, respectively. These are analytic expectations for different samples, not observed pass counts. See [overlap.py](overlap.py) and [overlap.json](overlap.json).


### Paper text and release code

The paper (page 4) describes at least one attributed member. The pinned release sets `MIN_PRESENT` to two. After the main comparison we repeated the **six-resolution** experiment with the paper's one-hit rule, keeping all memberships and the discovery conditioning frozen. This sensitivity check used the same data. In each row below every eligible pair fell below 0.7 on whole-group removal. Consequently no interval qualified under either screen. The prediction in [ONEHIT.md](ONEHIT.md) held.

| Evaluation set | Prompts | Eligible original pairs | Eligible signed or paired | Eligible absolute |
|---|---:|---:|---:|---:|
| Confirmation prose | 1,536 | 296 | 278 | 297 |
| Exploratory prose | 512 | 74 | 77 | 73 |
| Entry copying | 512 | 257 | 434 | Not applicable |
| Slots copying | 512 | 185 | 507 | Not applicable |

These are 2,478 method-specific pairs. Some interventions recur across methods. [Audit the one-hit run](audit_onehit.py) checks the original two-hit subset, and the GPU run checked assignment and coverage against saved arrays. This extra check does not replace the original expanded-list analysis.


## 3. Can a fixed set move an answer?

Each small world has two tables with two entries each. Change the key, the table, or both. Reverse both tables and change the key to preserve the answer. This gives eight versions and four distinct ordinary answers. We used 192 discovery worlds, 32 for choosing a single community, and two unseen templates of 64 worlds each. Four-letter sets and record numbers are disjoint. One template adds distractors. All 1,024 natural responses were correct, with four distinct winners on every comparison. We kept every test row.

**Community endpoint.** Using the two-hit screen, the expanded original list passed on two prompts and the paired replacements on none. These replacements match every original group's layer counts but choose units by the paired score below. No complete original group passed on 1% of prompts. In the paper grid the 17 matched replacements gave 16 distinct groups. The corresponding expanded lists both contain 12 distinct groups.

**Transfer endpoint.** Write a real donor's clean values into the recipient at each selected coordinate, recomputing other units. Use the entire vocabulary. For each fixed method aggregate discovery scores before testing. The signed contrast is the donor-minus-recipient activation difference times the gradient of the donor winner logit minus the recipient winner logit. The absolute contrast takes its magnitude. Our proposed paired score subtracts the magnitude of the same gradient times the activation change for the answer-preserving donor. The pooled community list is our extension to a transfer test, taking the first 128 distinct members in discovery rank order. The contrasts receive paired data and a different gradient. The original community procedure targets ablation and retention. These extra inputs and the unequal write norms prevent a direct algorithm ranking from this table.

| Set written | Entry hits / 512 | Slots hits / 512 | Total / 1,024 | Worlds with 8 of 8 |
|---|---:|---:|---:|---:|
| Community members pooled to 128 | 0 | 0 | 0 | 0 |
| Top-five frequency, 128 | 0 | 0 | 0 | 0 |
| Mean absolute clean attribution, 128 | 0 | 0 | 0 | 0 |
| Random, matching the paired method's layer counts | 0 | 0 | 0 | 0 |
| Single group chosen on calibration data | 0 | 0 | 0 | 0 |
| Absolute contrast, 128 | 8 | 16 | 24 | 0 |
| Signed contrast, 128 | 50 | 49 | 99 | 0 |
| Paired score with control penalty, 128 | 6 | 21 | 27 | 0 |
| Adaptive diagnostic, extra test-time gradients | 62 | 89 | 151 | 0 |
| All 136,192 coordinates in the window | 124 | 272 | 396 | 2 |

Hits are top choices equal to the natural combined donor's choice. The signed contrast got 54 edits within 0.10 total variation of a donor separated by more than 0.20 from each rival. The paired score got 16. Donor success alone leaves two explanations compatible, moving the selected answer and moving both selectors. No fixed 128-unit set succeeded across all eight variants of even one test world. The mean worst-case total variation across worlds remained near 1 for both signed and paired edits. The paired method's sham penalty helped on one template and hurt on the other. Predictions H1, H2 and H4 failed. H3 held. The 64-world simultaneous bound has radius 0.433 and is too wide to establish a small gain. [Results](results.json) include the paired world bootstrap, sham damage and edit norms.

**Interpretation.** The fixed contrast baseline beat our proposed penalty on donor top choices in both templates. The test leaves open whether retaining a small set works through responses to upstream changes, and whether a different kind of intervention transports an answer reliably. A next experiment would choose the earliest layer at which two edits diverge and release one downstream layer at a time. Register fresh recipients and require the correction to survive every key and table choice.

## 4. Reproduce the comparison

### No model required

Use Python 3.10 or later, with assertions enabled, in this directory.

```sh
python recount.py
python audit_replay.py
python audit_onehit.py
python separation.py
```

- [recount.py](recount.py) reads [edits.csv](edits.csv), [gates.csv](gates.csv), the numbered span files and both group lists. It verifies 1,024 transfer records, 3,072 initial prompt records and 18,687 interval records. It checks every required interval for every surviving group, all common-pair counts, coverage, paired transitions and selected original summary statistics. Initial attribution assignments and initial pass flags are inputs to this recount. The GPU experiment produced them. The recount cannot independently measure the model.
- The copying row is eight times the zero-based world number plus the row within the world. Roles O, K, T, D, X denote original, key, table, combined donor and other. In [banks.json](banks.json) and [wiki_banks.json](wiki_banks.json), coordinate ID is 9,728 times (layer minus 20) plus the within-layer index. Prefixes c, s, a and p indicate original, signed, absolute and paired. The final two interval indices are inclusive indices into sorted member layers. The numerical columns are global removal, local removal, only members plus hubs, and hubs only.
- [audit_replay.py](audit_replay.py) checks that [replay.json](replay.json) covers every passing original and pooled copying interval, including repeated thresholds and exact member IDs. [audit_onehit.py](audit_onehit.py) checks [onehit.csv](onehit.csv), including all original two-hit cases. [separation.py](separation.py) checks the illustrative example.
- [Original design](PLAN.md), [matched amendment](MATCH.md), [prose design](NATURAL.md), [exploratory screen analysis](OVERLAP.md), [confirmation](CONFIRM.md), [replay](REPLAY.md) and [one-hit sensitivity](ONEHIT.md) were written in that order. These are local plans released with the results, without an independent registration timestamp. [confirm.inputs](confirm.inputs) records pre-confirmation hashes. The later one-hit run added the optional `min_hits=2` argument to [evaluate.py](evaluate.py) in place of the literal 2 in the assignment comparison. To compare its earlier hash, remove `,min_hits=2` from the definition and restore `len(cc&a)>=2`. Hash LF text. The first copy generator rejected duplicate prompts before any model results. The amendment records the added unique tags.

### Recompute on a GPU

Use a clean working directory containing just the Python files. The study ran in stages on an RTX 3060 with 12 GB. [runtime.json](runtime.json) records the inference versions. Inference needs PyTorch, Transformers, NumPy and the model tokenizer. The graph stage needs NumPy and Numba. Set `GRAPH_PYTHON` to a Python executable for that stage if needed. Different hardware, software or ties can change exact rankings. The original run used separate checkpoint loads. [study.py](study.py) consolidates the stages for a rerun. We tested the computation stages and the published recount separately.

1. Set `QWEN_DIR` to a local copy of the exact snapshot above. The scripts load local weights only. Keep this directory separate from the code.
2. Export the ordered test and validation rows of WikiText-103-raw-v1 as separate UTF-8 JSONL files with the original `text` field, including whitespace. Run `python prepare_encyclopedia.py test test.jsonl test.json` and `python prepare_encyclopedia.py validation validation.jsonl validation.json`. The script checks a content hash for each ordered collection of article records. Archive hashes can differ due to wrapper metadata. The published [test offsets](wiki_split.json) and [validation offsets](valid_split.json) use article indices and tokenizer positions. No article content or model weights are distributed here.
3. Set `WIKI_JSON` and `WIKI_VALIDATION` to those two absolute JSON paths. Run `python study.py`. Its first worker builds the structured prompts and runs the transfer experiment. Its second performs prose discovery, the held-out evaluations, replay and one-hit check. Use [matched.json](matched.json) to compare both screens, [prose.json](prose.json) for initial discovery results, and [results.json](results.json) for the structured task. Rerunning the plans does not restore the independence of an already inspected sample.

### The limit of this comparison

Goodfire Figure 12 tested all 128 retained subsets of a particular seven-neuron Llama copying group. No evaluated Qwen community of exactly seven members had 100 qualifying full-span prompts. We could not reproduce this part. Picking seven individual neurons out of a larger successful Qwen span would change the test. The optional [Llama script](llama_seven.py) encodes that published group's indices and checks for 100 eligible cases before enumerating subsets. We verified the 128 distinct mask definitions only. It was never used to obtain these measurements.

For the intervention framework see also [Geiger, Lu, Icard and Potts, Causal Abstractions of Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2021/file/4f5c422f4d49a5a807eda27434231040-Paper.pdf). The contribution here is this comparison, the controls and the worked example. We do not claim priority for neuron communities, interchange interventions, gradient attribution or clustering.
