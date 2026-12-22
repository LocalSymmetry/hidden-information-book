"""Seven small checks of the reductions in chapter 18. No checkpoint or network.

Run with Python 3.10+, NumPy and SciPy. These examples can reveal a mismatch
between formulas. Historical priority and general proofs need separate evidence.
"""
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import linprog, minimize_scalar
from scipy.special import expit, softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from one_channel import build, minimum_cosine


def partial_regression():
    # Tied columns need not have unique coefficients.
    z = np.array([[1, 1], [1, 1], [0, 0], [0, 0]], float)
    d = np.array([[1, 2], [-1, -2], [1, 2], [0, 0]], float)
    y = np.array([0., 2., 4., 3.])

    def residual(a, b):
        return b - a @ np.linalg.lstsq(a, b, rcond=None)[0]

    r = residual(z, y)
    fit = residual(np.column_stack((z, d)), y)
    w = residual(z, d)
    gain = r @ r - fit @ fit
    assert gain > 0
    assert_allclose(gain, np.linalg.norm(w @ np.linalg.pinv(w) @ r)**2)
    v = d @ np.array([-2., 1.5])
    assert_allclose(np.linalg.norm(v-r)**2 - np.linalg.norm(-v-r)**2, -4*r @ v)
    # Keep the same 16 indices in both assignments.
    idx = [0, 0, *range(1, 16)]
    a = np.array([-.5, *range(2, 17)])[idx]
    b = np.array([1.5, *range(2, 17)])[idx]
    odd = np.array([.75, .25] + [.5]*15)
    assert_allclose(odd*a + (1-odd)*b, np.arange(17))
    assert np.sum(((a+b)/2 - np.arange(17))**2) == .5


def drift():
    # Exact rational arithmetic catches a tie that floats may break.
    r = Fraction(3, 2)
    s = [sum(r**(2*i) for i in range(t)) for t in range(17)]
    threshold = {t: 1/(s[t]*s[t+1]) + 1/(t*(t+1)*r**(2*t)) for t in range(1, 16)}
    assert all(threshold[t] > threshold[t+1] > 0 for t in range(1, 15))
    for variance in [0, threshold[1], threshold[7], Fraction(1, 10000)]:
        risks = {}
        drift_var = 0
        for t in range(1, 17):
            drift_var = r*r*drift_var + variance
            assert drift_var == variance*s[t]
            risks[t] = Fraction(1, t) + 1/s[t] + drift_var
        for t, h in threshold.items():
            assert risks[t+1]-risks[t] == r**(2*t)*(variance-h)
        best = [t for t, v in risks.items() if v == min(risks.values())]
        if variance in threshold.values():
            first = next(t for t, h in threshold.items() if variance >= h)
            assert best == [first, first+1]
        else:
            assert best == ([16] if variance == 0 else [7])


def fair_pca():
    # Independent direct search over lines in the plane vs the eigenvalue problem.
    theta = np.arange(12000)*np.pi/12000
    lines = np.array([np.cos(theta), np.sin(theta)])
    for a, b, expected in [
        (np.diag([1., 0.]), np.diag([0., 1.]), .5),
        (np.diag([.6, .4]), np.diag([.95, .05]), .6),
    ]:
        def top(t):
            return np.linalg.eigvalsh(t*a+(1-t)*b)[-1]
        bound = min(top(0), top(1), minimize_scalar(top, bounds=(0, 1), method='bounded').fun)
        retained = [(lines*(m @ lines)).sum(axis=0) for m in (a, b)]
        assert_allclose([bound, np.min(retained, axis=0).max()], expected)
    readers = lines[:, [0, 4000, 8000]].T
    assert_allclose(((readers @ lines)**2).min(axis=0).max(), .25)
    assert_allclose(readers.T @ readers / 3, np.eye(2)/2, atol=1e-14)


def common_channel():
    # Cheng et al., equation (22), before log2(1+x).
    def max_min(h):
        a, b = np.sum(h*h, axis=1)
        c = abs(h[0] @ h[1])
        if min(a, b) <= c:
            return min(a, b)
        return (a*b-c*c)/(a+b-2*c)

    rng = np.random.default_rng(18)
    outcomes = set()
    for i in range(100):
        if i < 2:
            t = np.array([[1., 0.], [.6, .8]])
            power, gain, error = [9/25, 9/20][i], np.ones(2), np.full(2, .25)
        else:
            t = rng.normal(size=(2, 3))
            power, gain, error = rng.uniform(.1, 3), rng.uniform(.2, 3, 2), rng.uniform(.02, .9, 2)
        norm = np.linalg.norm(t, axis=1)
        q = [minimum_cosine(x, e) for x, e in zip(gain*np.sqrt(power)/norm, error)]
        h = t/(norm*q)[:, None]
        possible = build(*t, power, gain, error) is not None
        assert possible == (max_min(h) >= 1-1e-10)
        if i < 2:
            assert possible == bool(i)
        outcomes.add(possible)
    assert outcomes == {True, False}


def fixed_key():
    # Enumerate actual labels and compute both negative log likelihoods directly.
    rng = np.random.default_rng(185)
    m = rng.normal(size=(4, 3, 4))  # runs, groups, views
    mass = rng.uniform(.1, .9, size=m.shape)
    signs = np.array([1, -1, -1, 1])
    d = np.diff((m*signs).mean(axis=2), axis=0)
    keys = np.array(list(product([-1, 1], repeat=3)))
    for budget in [np.ones_like(m), mass]:
        def losses(key):
            aligned = m*signs*key[:, None]
            return -np.log(budget*expit(aligned)).mean(axis=(1, 2))

        changes = np.diff([losses(k) for k in keys], axis=1)
        c = (np.log(2*np.cosh(m/2))-np.log(budget)).mean(axis=(1, 2))
        expected = c[-1]-c[0] + np.abs(d.sum(axis=0)).mean()/2
        assert_allclose(changes.sum(axis=1).max(), expected)
        assert changes.max(axis=0).sum() > expected
        # Here groups 0 and 1 have opposite totals. Sharing a sign lowers the maximum.
        tied = changes[keys[:, 0] == keys[:, 1]].sum(axis=1).max()
        a, b, e = d.sum(axis=0)
        assert_allclose(tied, c[-1]-c[0] + (abs(a+b)+abs(e))/6)
        assert tied < expected - 1e-12


def curvature():
    # An outside logit has both a slope and a second derivative.
    def second(f, z):
        h = 0.0005
        return (-f(z+2*h)+16*f(z+h)-30*f(z)+16*f(z-h)-f(z-2*h))/(12*h*h)

    for a, b, sign in [(.1, -.04, -1), (1., 0., 1), (.5, 0., 0)]:
        def prob(m):
            return softmax([m/2, -m/2, .3+a*m+b*m*m])

        def reciprocal_mass(q):
            return 1/prob(np.log(q/(1-q)))[:2].sum()

        def reciprocal_b(x):
            return 1/prob(np.log(x))[1]

        p0, p1 = prob(-1), prob(1)
        m0, m1 = p0[:2].sum(), p1[:2].sum()
        for m in np.linspace(-.9, .9, 19):
            p, q, x = prob(m), expit(m), np.exp(m)
            hqq = second(reciprocal_mass, q)*(q*(1-q))**2 / reciprocal_mass(q)
            uxx = second(reciprocal_b, x)*x*x / reciprocal_b(x)
            test = p[2]*(2*b + (a+2*b*m)**2 - .25)
            assert_allclose([hqq, uxx], test, atol=2e-7, rtol=0)
            t = (q-expit(-1))/(expit(1)-expit(-1))
            weight = t*m0/((1-t)*m1+t*m0)
            mix = (1-weight)*p0 + weight*p1
            assert_allclose(mix[0]/mix[1], x)
            if sign:
                assert np.all(sign*(p[:2]-mix[:2]) > 0)
            else:
                assert_allclose(p, mix)


def winner():
    # Solve the two sets of loss constraints separately using a linear program.
    # Its objective is the minimum lead of a specified challenger over all rivals.
    cases = [
        ([[.8, .2], [.45, .55]], [1., 1.]),
        ([[.8, .2], [.3125, .6875]], [1., 1.]),  # best case is a tie
        ([[.8, .2], [.22, .78]], [.99, 1.]),
        ([[.8, .2], [.22, .78]], [.60, .75]),
        ([[.5, .3, .2], [.5, .3, .2]], [1., 1.]),
        ([[.8, .1, .1], [.1, .7, .2]], [1.6, 1.1]),
        ([[.8, .1, .1], [.1, .7, .2]], [.8, 1.1]),
    ]
    seen = set()
    for probs, ratios in cases:
        p = np.asarray(probs)
        n, k = p.shape
        old = np.linspace(.4, .6, n)
        new = old*ratios
        assert np.all((new > 0) & (new <= 1))
        g = np.exp(np.log(p).mean(axis=0))
        z, a = g.sum(), g.argmax()
        rho = min(1., np.exp(np.log(ratios).mean()))
        for b in range(k):
            if b == a:
                continue
            # Encode old conditional and full loss for each key, in probability units.
            lhs, rhs = [], []
            for before, after in [(np.ones(n), np.ones(n)), (old, new)]:
                old_loss = -np.log(before[:, None]*p).mean(axis=0)
                lhs.extend(np.c_[-np.eye(k), np.zeros(k)])
                rhs.extend(-np.exp(-old_loss - np.log(after).mean()))
            for other in set(range(k)) - {b}:
                lhs.append(np.r_[np.eye(k)[other]-np.eye(k)[b], 1.])
                rhs.append(0.)
            sol = linprog(np.r_[np.zeros(k), -1.], A_ub=lhs, b_ub=rhs,
                          A_eq=[np.r_[np.ones(k), 0.]], b_eq=[1.],
                          bounds=[(0, 1)]*k + [(None, None)], method="highs")
            if rho < z-1e-12:
                assert sol.status == 2  # infeasible
                seen.add('infeasible')
                continue
            assert sol.success
            gap = (g[b]+rho-z-g[a])/rho
            assert_allclose(sol.x[-1], gap, atol=1e-10)
            seen.add('tie' if abs(gap) < 1e-10 else 'win' if gap > 0 else 'loss')
    assert seen == {'win', 'tie', 'loss', 'infeasible'}


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit("Run without -O to enable assertions.")
    for i, check in enumerate([partial_regression, drift, fair_pca, common_channel,
                               fixed_key, curvature, winner], 1):
        check()
        print(f"18.{i}  {check.__name__}  passed")
