"""Recompute the geometric comparisons in Chapter 8 and their seven-point ranks.

Needs NumPy and SciPy. These tests catch inconsistent figures or examples.
Proofs of cancellation at *all* weights are in Chapters 7–9.
"""

from math import exp, expm1, fsum

import numpy as np
from activation_atlas import PATTERNS, PROBES, contributions
from activation_reference import EXTRA_PATTERNS, REFERENCE
from scipy.special import expit, ndtr


def relu(x):
    return np.maximum(0, x)


def evaluate(z, u, bias):
    """Each column is a point. Rows use independent choices of the weights."""
    hard = np.clip(0.5 + z / 6, 0, 1)
    silu = z * expit(z)
    gelu = z * ndtr(z)
    # One admissible sector selector for the two-ReLU-layer family.
    return (
        (z,),
        (relu(z), relu(z) - 0.2 * relu(-z)),
        (relu(relu(z) - relu(u) - relu(-u)),),
        (relu(z) ** 2,),
        (np.tanh(z), np.sin(z)),
        (expit(z), hard),
        (silu, gelu, z * hard),
        (np.logaddexp(0, z),),
        (u * silu, u * gelu),
        (np.where(z >= 0, z, np.expm1(z)), 1.0507 * np.where(z >= 0, z, 1.67326 * np.expm1(z))),
        (np.exp(z),),
        (relu(z + bias),),
    )


def compare():
    def ray(a):
        return exp(a) * expm1(a) ** 2

    assert round(ray(1), 6) == 8.025707
    assert ray(0.0001) > 0 and round(ray(0.0001), 6) == 0
    assert abs(ray(0.0002) / ray(0.0001) - 4) < 0.001
    rng = np.random.default_rng(817)
    n = 1024
    weights = rng.standard_normal((n, 2))
    second = rng.standard_normal((n, 2))
    biases = rng.standard_normal((n, 1))
    readings = {}
    for name, points in (PATTERNS | EXTRA_PATTERNS).items():
        x, y, t = np.asarray(points).T
        coords = np.stack((x, y))
        tests = evaluate(weights @ coords, second @ coords, biases)
        readings[name] = [[np.max(np.abs(result @ t)) for result in family] for family in tests]
    for i, (probe, (_, _, contrast, _)) in enumerate(zip(PROBES, REFERENCE, strict=True)):
        for name in PATTERNS:
            visible = name not in probe.cancellations
            _, terms = contributions(probe, name)
            assert (abs(fsum(terms)) > 1e-8) == visible, (probe.name, name)
            # Compare each listed variant, including the hard and smooth gates.
            assert all((abs(result) > 1e-8) == visible for result in readings[name][i]), (
                probe.name,
                name,
            )
        if contrast is not None:
            assert max(readings[contrast][i]) < 1e-10, (probe.name, contrast)
    # The two probes in the horizontal example reverse the triangle comparison.
    assert max(readings["Squared"][1]) > 1 and max(readings["Triangles"][3]) > 0.1
    print("PASS 60 comparisons at 1,024 weights each, all listed variants and ten invisible changes")


def ranks():
    rng = np.random.default_rng(205)
    x = np.arange(-3.0, 4.0)
    w = np.linspace(-4.0, 4.0, 801)[:, None]
    z = w * x
    u = rng.uniform(-2.0, 2.0, w.shape) * x
    b = rng.uniform(-2.0, 2.0, w.shape)
    classes = evaluate(z, u, b)
    expected = (1, 2, 2, 2, 3, 4, 4, 5, 4, 6, 7, 7)
    tested = 0
    for desc, family, rank in zip(REFERENCE, classes, expected, strict=True):
        for r in family:
            assert np.linalg.matrix_rank(r) == rank, (desc[0], np.linalg.svd(r, compute_uv=False))
            tested += 1
    for exponent in (3, 4, 5):
        assert np.linalg.matrix_rank(relu(z) ** exponent) == 2
    for bias, rank in ((0.57, 7), (-0.57, 6)):
        assert np.linalg.matrix_rank(relu(z + bias)) == rank
    for bias, rank in ((0.3, 7), (np.pi / 2, 4), (np.pi, 3)):
        assert np.linalg.matrix_rank(np.sin(z + bias)) == rank
    print("PASS", tested + 8, "seven-point rank checks, including powers and fixed biases")


if __name__ == "__main__":
    compare()
    ranks()
