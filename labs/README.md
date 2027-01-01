# Experiments and checks for both volumes

The [chapter notes](attribution/README.md) compare the mathematics with earlier work. For the 20 chapters outside Chapter 18 run `python3 attribution/check.py`. The [loop notes](chapter18/README.md) and `python3 chapter18/check.py` cover the remaining seven numbered results. Both scripts use NumPy and SciPy. Install them with `python3 -m pip install -r requirements.txt` from this directory.

These labs extend the embedded examples. Run them from this directory with Python and NumPy. The reference run used NumPy 2.4.6. No accelerator or network access is needed for the matrix checks.

```sh
python protected_bank.py
python raw_bank.py
python one_channel.py
python digits_readouts.py /path/to/digits.csv.gz --json results.json
```

## Three checks on the reported numbers

[recount](recount/README.md) recomputes the intervals and $p$ values in Chapters 17, 18 and 20 from the recorded counts. It also recomputes the pass and fail decisions in Chapter 17 from the [saved results](evidence/2026-12-31-ch17-ch18-review/README.md). It runs in under a second.

[comparison](comparison/README.md) trains nine small models on pairs of handwritten digits. Four of them have a hidden layer that adds nothing. Chapter 9 explains why.

[keys](evidence/2026-12-31-ch17-keys/README.md) recounts the test in Chapter 17 that changes one set of keys at a time. It starts from the KL of each text and needs no model.

```sh
python recount/check.py
python evidence/2026-12-31-ch17-keys/check.py
python comparison/compare.py /path/to/digits.csv.gz --json comparison/results.json
```

## The handwriting exercise

Download [digits.csv.gz](https://github.com/scikit-learn/scikit-learn/raw/refs/heads/main/sklearn/datasets/data/digits.csv.gz) without unpacking it. The script checks the compressed SHA-256 hash. The expected Git blob is `e191a13019b607d4477d1031503ab46218e21040`. The measurements for ten seeds are in [digits_results.json](digits_results.json).

E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We re-split the 1,797 examples distributed through scikit-learn, scale pixels by 16 and construct parity targets. No images are redistributed in this repository.

The study uses one fixed random split and ten starts. Our prespecified full-tuning predictions were median parity accuracy above 90%, a digit accuracy decline of at least 25 percentage points, and median digit recovery at least 80%. The first two passed. The third missed. The zero-training grouped comparator was added during review. No test-dependent choice of epoch or width was made. Parity log loss uses the correct binary class. Digit recovery uses a least-squares fit to the original training logits. The protected comparison uses only the frozen-trunk arm. The gain cap applies to additive perturbations after the bank.

## Which old answer survives?

[CorePool.lean](CorePool.lean) checks the nonnegative sum in the proof of Theorem 14.1 under its balance, sign, tie and feasibility assumptions. Run `lean CorePool.lean` with Lean 4.33.0. The sorting argument, construction of the pools, convexity and KL formulas are proved in the chapter and are outside the scope of the Lean file.

Run these from the labs directory.

```sh
python rank_cost.py
python conditional_digits.py /path/to/digits.csv.gz --json ink_run.json
```

[Theorem 14.1](https://localsymmetry.github.io/hidden-information-book/study02.html#the-cost-of-a-lost-rank) gives the smallest KL divergence that can make specified winners lose their strict lead. `rank_cost.project(q, requests, reverse=False)` returns the cost, an attaining distribution and the pools. For example, use `q=[.54,.06,.36,.04]` and `requests=[([0,1],1),([2,3],1)]`. Setting `reverse=True` gives about 0.511 nats. The lab checks 896 cases against enumeration of competitor and tie sets plus targeted edge cases. Use positive, normalized, ordinary-scale inputs. The code uses floating point, with series expansions for near ties. It is not a certified interval solver.

[Conditional handwriting](https://localsymmetry.github.io/hidden-information-book/study02.html#change-one-answer-and-keep-the-others) uses the data and training split above. [Reference run](conditional_digits.json) contains all ten fits in seed order 0 through 9. The same digit backbone training is repeated for each start. The target is high ink when the raw pixel sum is strictly above the training median. Odd output mass is the new binary score. Its threshold is 0.5. The old parity label is available only for the conditional accuracy diagnostic. Ties count as failure for digit and winner measures. The loss columns named `forward` and `reverse` compare the original and new ten-way distributions, in nats averaged over test examples. The script checks the first-place lower bounds per example for all groups losing their original winner.

The ten-output models use Adam, 150 steps at 0.01 from the old model. Both 33-parameter gate variants start at zero with the same schedule. The tilt adds the predicted logit to the old odd-versus-even log odds. The gate replaces those log odds. Each uses binary supervision alone and a frozen conditional branch. The uniform control changes only the within-group rule. The teacher condition uses extra information from the original conditional probabilities. These procedures optimize different objectives. No human preferences or reward-model training enters this experiment.

Before scoring, we predicted median ink accuracy at least 75% for the gate and a deficit of at most three percentage points against full tuning. The accuracy prediction failed. The deficit was 0.92 points. The frozen branch kept every conditional winner. The two ways of allocating the learned group mass agreed on the ink probabilities within numerical tolerance.

The residual tests are exploratory on the same split. We changed the gate input without changing its 150-step schedule, and separately extended the original gate to 1,500 steps. Centered inputs subtract training means. A fixed orthonormal projection uses NumPy generator seed 675. The expected accuracy after shuffling held-out ink labels within digit is computed analytically from held-out class frequencies, only after fitting. The two exploratory predictions of over 80% with centered pixels and a gate advantage of at least five points over the within-digit expectation both held. The known-sum feature uses the label rule itself. Recovery uses only the new ten probabilities and the old odd mass. The maximum absolute discrepancy was below 1e-14 for all follow-up gates and no original digit decision changed. Raw and centered pixel gates do not depend on digit initialization, so their repeated ink scores count as one fit each.

## Analyze a pair of low-rank corrections

Supply two row-convention corrections `h @ U1 @ C1` and `h @ U2 @ C2` on the same input. Biases and any other branch computations are separate. Reduce them to small coordinates without forming square hidden-width arrays.

```python
import numpy as np
from protected_bank import fair, reliable

def compare(U1, C1, U2, C2, width):
    U1, C1, U2, C2 = [np.asarray(t, dtype=float) for t in (U1, C1, U2, C2)]
    common = np.linalg.qr(np.column_stack((U1, U2)))[0]
    x, y = [np.linalg.qr(c.T)[1] @ (common.T @ u).T
            for u, c in [(U1, C1), (U2, C2)]]
    v, errors, lower, upper, mix = fair(x, y, width)
    bank, heads, energy = reliable(x, y)
    # Project a row input h with h @ shared, then use the selected reader.
    shared = common @ v
    readers = [shared.T @ u @ c for u, c in [(U1, C1), (U2, C2)]]
    return shared, readers, errors, (lower, upper), energy
```

The QR reductions preserve input inner products and each map's output norm. The width test uses two **normalized** errors. The energy calculation prices **exact unnormalized** maps at unit gain. It returns a different bank. A small gap between the lower and upper error bounds checks the computed solution. Float64 results are numerical checks. The model-specific summaries in [reader_geometry.json](reader_geometry.json) describe the last archived fit for each model. The independent calibration factors are not included. The geometry is reproducible on your own pair. There are no claims here about end-to-end model accuracy or runtime.

## One shared score under a hard energy cap

Theorem 18.4 in Study 11 handles two scalar readers with different error budgets. The lab constructs a direction and both gains, checks boundary cases and compares 80 asymmetric problems with a grid of 65,536 lines. It also computes the follow-up handwriting estimates from the ten unit-gain energies saved in the original run. For two unit score rows, subtract 1 from the two-reader energy to get the sine of the angle between their lines. The cosine of half that angle is the best common absolute correlation. Substitute it into the clipped scalar error in Study 11. This reuses training-table statistics and does not re-evaluate held-out images.

## Seven arguments in Chapter 18

[Who proved what?](chapter18/README.md) traces the mathematics to earlier work. With NumPy and SciPy installed, run `python3 -B chapter18/check.py` from this directory. It compares the seven formulas with separate calculations. The [Ouro replay](recordings/README.md) checks the stored measurements.

## Older checks

The scripts `run_all_book_labs.py`, `verify_practice_problems.py`, `verify_edition2_labs.py` and `verify_unified_theory_lab.py` are separate checks. A numerical check of a worked example does not certify its general proof.
