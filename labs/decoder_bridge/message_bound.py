"""Check the finite-message bound (Theorem 14.3). Python standard library only.

For the optional Qwen audit pass the path to test.npz created by run.py.
Only that step requires NumPy.
"""
from fractions import Fraction as Q
from itertools import product, permutations
from random import Random
from pathlib import Path
import sys

def matrix(n, rng):
    nums = [[rng.randrange(10) for _ in range(n)] for _ in range(n)]
    return [[Q(x, sum(r)) if sum(r) else Q(1, n) for x in r] for r in nums]

def verify(a, b):
    n = len(a)
    p = [sum(a[i][m] * b[m][i] for m in range(n)) for i in range(n)]
    eps = 1 - min(p)
    if 2 * eps >= 1:
        return False
    ids = [max(range(n), key=lambda m: b[m][i]) for i in range(n)]
    assert len(set(ids)) == n
    for i, m in enumerate(ids):
        assert b[m][i] >= 1 - eps
        assert 1 - a[i][m] <= eps / (1 - eps)
    return True

def checks():
    count = 0
    q = [Q(i, 10) for i in range(11)]
    for x, y, u, v in product(q, repeat=4):
        count += verify([[x, 1-x], [y, 1-y]], [[u, 1-u], [v, 1-v]])
    for i in range(50):
        e = Q(i, 100)
        a = [[1-e/(1-e), e/(1-e)], [0, 1]]
        b = [[1, 0], [e, 1-e]]
        assert verify(a, b) and a[0][0] == 1-e/(1-e)
        assert a[0][1] * b[1][1] == e
    rng = Random(120)
    for n in range(2, 11):
        for _ in range(12):
            order = rng.sample(range(n), n)
            a, b = matrix(n, rng), matrix(n, rng)
            for i, m in enumerate(order):
                for j in range(n):
                    a[i][j] = (4 * (j == m) + a[i][j]) / 5
                    b[m][j] = (4 * (j == i) + b[m][j]) / 5
            assert verify(a, b)
    print("Checked all 14641 two-state tenths-grid pairs,", count,
          "eligible, 50 sharp examples and 108 larger exact rational pairs.")

def audit(filename):
    import numpy as np, json
    with np.load(filename) as f:
        m = f['route'].astype('float64')
    # Normalize stored entries to remove single-precision row-sum error.
    m = m / m.sum(-1, keepdims=True)
    worlds = json.loads(Path(filename).with_suffix('.json').read_text())
    expected = np.array([r['maps'] for r in worlds])
    targets = np.take_along_axis(expected[:, 1], expected[:, 0], axis=1)
    p = np.take_along_axis(m[:, 0] @ m[:, 1], targets[..., None], axis=2)[..., 0]
    eps = 1 - p.min(-1)
    eligible = eps < .5
    codes = np.take_along_axis(m[:, 1].argmax(1), targets, axis=1)
    mass = np.take_along_axis(m[:, 0], codes[..., None], axis=2)[..., 0]
    assert all(len(set(row)) == 8 for row in codes[eligible])
    assert np.all(mass[eligible].min(1) + 1e-12 >= 1-eps[eligible]/(1-eps[eligible]))
    print(dict(contexts=len(p), eligible=int(eligible.sum()), min_correct=float(p.min()),
               guaranteed_min_code_mass=float(1-eps.max()/(1-eps.max())),
               observed_min_code_mass=float(mass.min()), aligned=int((codes == expected[:,0]).sum())))
if __name__ == '__main__':
    checks()
    if len(sys.argv) > 1:
        audit(sys.argv[1])
