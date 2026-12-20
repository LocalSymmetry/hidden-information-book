# Reader experiments for Chapters 14, 15 and 18

These labs extend the embedded examples. Run them from this directory with Python and NumPy. The reference run used NumPy 2.4.6. No accelerator or network access is needed for the matrix checks.

```sh
python protected_bank.py
python raw_bank.py
python one_channel.py
python digits_readouts.py /path/to/digits.csv.gz --json results.json
```

## The handwriting exercise

Download [digits.csv.gz](https://github.com/scikit-learn/scikit-learn/raw/refs/heads/main/sklearn/datasets/data/digits.csv.gz) without unpacking it. The script checks the compressed SHA-256 hash. The expected Git blob is `e191a13019b607d4477d1031503ab46218e21040`. The measurements for ten seeds are in [digits_results.json](digits_results.json).

E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We re-split the 1,797 examples distributed through scikit-learn, scale pixels by 16 and construct parity targets. No images are redistributed in this repository.

The study uses one fixed random split and ten starts. Our prespecified full-tuning predictions were median parity accuracy above 90%, a digit accuracy decline of at least 25 percentage points, and median digit recovery at least 80%. The first two passed. The third missed. The zero-training grouped comparator was added during review. No test-dependent choice of epoch or width was made. Parity log loss uses the correct binary class. Digit recovery uses a least-squares fit to the original training logits. The protected comparison uses only the frozen-trunk arm. The gain cap applies to additive perturbations after the bank.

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

Theorem 18.4 handles two scalar readers with different error budgets. The lab constructs a direction and both gains, checks boundary cases and compares 80 asymmetric problems with a grid of 65,536 lines. It also computes the follow-up handwriting estimates from the ten unit-gain energies saved in the original run. For two unit score rows, subtract 1 from the two-reader energy to get the sine of the angle between their lines. The cosine of half that angle is the best common absolute correlation. Substitute it into the clipped scalar error in Chapter 18. This reuses training-table statistics and does not re-evaluate held-out images.

## Older checks

The scripts `run_all_book_labs.py`, `verify_practice_problems.py`, `verify_edition2_labs.py` and `verify_unified_theory_lab.py` are separate checks. A numerical check of a worked example does not certify its general proof.
