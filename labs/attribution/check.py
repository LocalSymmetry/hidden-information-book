"""Recalculate small cases in the comparison notes. No network or model downloads.

Run with Python 3.10+ and the two packages in labs/requirements.txt.
These examples can expose a bad constant, assumption or inequality. Passing
them cannot establish a general theorem, priority or a model's performance.
The separate labs/chapter18/check.py covers the seven loop results.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache, reduce
from itertools import combinations, permutations, product
from math import ceil, comb, exp, factorial, fsum, log, log2, pi, sqrt, tanh
from operator import xor

import numpy as np
from numpy import linalg as la
from numpy.testing import assert_allclose
from scipy.optimize import linprog, minimize
from scipy.special import expit, rel_entr, softmax


def close(observed, expected):
    assert_allclose(observed, expected, rtol=1e-10, atol=1e-11)


def reports():
    # 1.1 and 1.2. Exhaust the two-purchase example. The four reports
    # form a pipeline. Sorting forgets the merchant before keeping just the maximum.
    accounts = [(a, 1010 - a) for a in range(1, 1010)]
    conflicts = []
    for report in (lambda p: p, lambda p: tuple(sorted(p)), max, lambda p: True):
        groups = defaultdict(set)
        for pair in accounts:
            groups[report(pair)].add(pair[0] >= 500)
        conflicts.append(sum(len(v) > 1 for v in groups.values()))
    assert conflicts == [0, 499, 499, 1]
    assert len({a >= 500 for a, _ in accounts}) == 2
    # The centroid attains a larger radius than the pair bound.
    tri = np.array([[0, 0], [2, 0], [1, sqrt(3)]])
    close([la.norm(a-b) for a, b in combinations(tri, 2)], [2]*3)
    close(la.norm(tri-tri.mean(0), axis=1), [2/sqrt(3)]*3)


def tables():
    # 2.1. The diagonal is forbidden in the cycle example only.
    tables = [np.eye(3, dtype=int)[list(p)] for p in permutations(range(3))]
    x, y = [t for t in tables if t.trace() == 0]
    assert np.count_nonzero(x-y) == 6
    for a in (x, y):
        for rows, cols in product(combinations(range(3), 2), repeat=2):
            assert set(rows).intersection(cols)  # each rectangle hits a forbidden cell
    p = np.eye(3)-np.ones((3, 3))/3
    assert la.matrix_rank(p @ np.eye(3) @ p) == 2
    assert len({(1, 3, 9) @ t @ (0, 1, 2) for t in tables}) == 6
    assert not any(a != b and b != c and c != a for a, b, c in product(range(2), repeat=3))


def pooling():
    # 3.1. The mean and the centered rows have zero cross-covariance.
    for length in range(1, 8):
        m = np.ones(length)/length
        h = np.eye(length)-m
        close(h @ m, 0)
        close(h @ h, h)
    # Orthogonality is insufficient for non-Gaussian inputs.
    signs = np.array(list(product([-1, 1], repeat=2)))
    average = signs.mean(1)
    close(((signs-average[:, None])**2).sum(1), 2*(1-abs(average)))
    for word, least in [("DWDWD", 0), ("WDDDW", -1)]:
        x = [int(c == "D") for c in word]
        y = [1-v for v in x]
        area = sum(x[i]*y[j]-x[j]*y[i] for i, j in combinations(range(len(word)), 2))
        assert area == 0 and min(np.cumsum([0, *(np.subtract(x, y))])) == least

    # 3.2. Compare fibers and then the costs of three corrections.
    pairs = list(product(range(2), repeat=2))
    relation = lambda f: {(u, v) for u, v in product(pairs, repeat=2) if f(u) == f(v)}
    nuisance = relation(lambda p: p[0])
    assert relation(lambda p: p) < nuisance < relation(lambda p: 0)
    r = np.array([-1., 1.])
    for a in (1, 2, 3):
        g = a*r
        close(np.mean((r-g)**2)-np.mean(r*r), np.mean(g*g)-2*np.mean(g*r))
    assert np.mean((r - 3*r)**2) == 4


def switches():
    x, y = np.array(list(product((-1, 1), repeat=2))).T
    basis = np.stack([np.ones_like(x), x, y, x*y])
    close(basis @ basis.T, 4*np.eye(4))

    def costs(records, target):
        for hidden in ((), (0,), (1,), (0, 1)):
            counts = defaultdict(Counter)
            for row in records:
                obs = tuple(x for j, x in enumerate(row) if j not in hidden)
                counts[obs][target(row)] += 1
            worst = log2(max(map(len, counts.values())))
            avg = sum(n*log2(sum(g.values())/n) for g in counts.values()
                      for n in g.values()) / len(records)
            yield worst, avg

    close(list(costs([(0, 0), (1, 0), (0, 1)], tuple)),
          [(0, 0), (1, 2/3), (1, 2/3), (log2(3), log2(3))])
    assert 4/3 < log2(3) < 2
    close(list(costs(list(zip(x, y)), lambda p: p[0]*p[1])), [(0, 0)] + [(1, 1)]*3)


def errors():
    # 5.1. Enumerate erasures (None) and corruptions in a ternary channel.
    words = list(product(range(3), repeat=3))
    for target in (lambda w: w[0], lambda w: w):
        for family in (words, [(i, i, i) for i in range(3)]):
            d = min(sum(i != j for i, j in zip(u, v)) for u, v in combinations(family, 2)
                    if target(u) != target(v))
            for t, s in product(range(3), range(4)):
                survives = True
                for r in product((None, 0, 1, 2), repeat=3):
                    if r.count(None) > s:
                        continue
                    answers = {target(w) for w in family
                               if sum(j is not None and i != j for i, j in zip(w, r)) <= t}
                    survives &= len(answers) <= 1
                assert survives == (d >= 2*t+s+1)
    labels = set(range(1, 19))
    assert {1, 2, 4, 8, 16} <= labels and 1 ^ 2 ^ 3 == 0
    assert 2**17 < 18*2**13 <= 19*2**13 < 2**18
    assert reduce(xor, labels) != 0
    assert reduce(xor, labels - {15} | {28}) == 0


def sensors():
    # 6.1. Rank deficient with a recoverable target. Use both states at the zero reading.
    a = np.array([[1., 1, 0], [0, 2, 0], [1, 3, 0]])
    b = np.array([[1., -2, 0], [1, 0, 0]])
    d = b @ la.pinv(a)
    close(d @ a, b)
    _, s, vh = la.svd(d)
    x = .25 * la.pinv(a) @ vh[0]
    close(la.norm(a @ x), .25)
    close(la.norm(b @ x - b @ -x), .5*s[0])
    close(a @ [0, 0, 1], 0)  # the last coordinate is unrestricted

    # U.5. Check the row budget on each cut by exhausting actual erasures.
    # This calculation uses coordinate subspaces. It makes no Gaussian draws.
    def exponent(planes, budget, deletions):
        rows = [j for j, count in enumerate(budget) for _ in range(count)]
        cuts, direct = [], []
        for mask in product((0, 1), repeat=len(planes)):
            outside = set().union(*(p for p, take in zip(planes, mask) if not take))
            c = len(set.union(*planes) - outside)
            if not c:
                continue
            total = sum(mask[j] for j in rows)
            cuts.append(max(0, total-deletions) - c + 1)
            for erased in combinations(range(len(rows)), deletions):
                kept = sum(mask[j] for i, j in enumerate(rows) if i not in erased)
                direct.append(kept-c+1)
        assert min(direct) == min(cuts)
        return min(cuts)

    planes = [{1, 2}, {2, 3}]
    assert exponent(planes, (2, 3), 0) == 2
    assert exponent(planes, (3, 3), 0) == 3
    assert exponent(planes, (3, 3), 1) == 2
    assert exponent([{1}, {1}], (1, 2), 1) == 2
    assert exponent([{1}, {2}], (3, 1), 1) == 0


def contrasts():
    ring = np.arange(-2, 3.)
    close((1, -2, 2, -2, 1) @ (ring*expit(ring)), 2*(tanh(1)-tanh(.5)))
    for w in np.linspace(-4, 4, 17):
        close((1, -2, 1) @ np.maximum(w*np.arange(1, 4), 0), 0)
    # 8.1. Check all odd-even cancellations on the two triangles.
    theta = np.arange(6)*pi/3
    vertices = np.column_stack((np.cos(theta), np.sin(theta)))
    signs = np.array([1, -1]*3)
    close(signs @ vertices, 0)
    for w in product(range(-3, 4), repeat=2):
        t = vertices @ w
        close(signs @ (t*expit(t)), 0)
        close(signs @ np.maximum(t, 0), 0)
        close(np.array([[1, 0], [0, 1], [-1, -1]]) @ w @ np.ones(3), 0)
    # A cubic can distinguish them.
    close(signs @ vertices[:, 0]**3, 1.5)


def dilations():
    # 8.2. Example of dominance in the coefficient equations.
    weights = (4, -5, 1)
    scales = (F(1, 3), F(2, 3), F(1))
    for n in range(5, 31):
        assert sum(abs(w)*q**n for w, q in zip(weights[:-1], scales[:-1])) < 1
        assert sum(w*q**n for w, q in zip(weights, scales)) > 0
    # For a flat, nonpolynomial remainder, sample the dilates away from zero.
    x = np.array([.5, 1, 2])
    t = x[:, None] * np.array(scales, float)
    assert la.matrix_rank((1+t)*np.exp(-1/t**2)) == 3
    # Outside the expansion hypothesis, modulation can give an exact relation.
    f = lambda u: u*np.sin(2*pi*np.log2(u))
    x = np.geomspace(.125, 4, 19)
    close(f(2*x), 2*f(x))


def shifts():
    x = np.arange(-3, 4)
    w = 2*pi*np.arange(7)/7
    for b, rank in [(pi/4, 7), (pi/2, 4), (0, 3)]:
        assert la.matrix_rank(np.sin(np.outer(w, x) + b), tol=1e-10) == rank
    angles = np.arange(6)*pi/3
    close(np.maximum(np.cos(angles) - abs(np.sin(angles)), 0), [1, 0, 0, 0, 0, 0])


def narrow_hinge():
    # The square is quadratic between hinges. Two-point Gaussian
    # quadrature on each segment therefore suffices.
    for b in (.01, .125, 1.):
        knots = [-1., -b, -b/2, -b/3, 1.]
        moment = 0
        for l, r in zip(knots, knots[1:]):
            for side in (-1, 1):
                w = (l + r + side*(r-l)/sqrt(3))/2
                raw = (1, -2, 1) @ np.maximum(b + np.arange(1, 4)*w, 0)
                moment += (r-l)*raw**2/4
        close(moment, b**3/36)
    assert ceil(log(.05)/log(299/300)) == 898
    assert not any(-.01 < i/50 < -.01/3 for i in range(-50, 51))
    # Differentiate RMS normalization numerically in orthogonal directions.
    x = np.array([3., 4])
    eps = .25
    norm = lambda y: sqrt(eps + y @ y / len(y))
    r = norm(x)
    for v, gain in [(x, eps/r**3), (np.array([-4., 3]), 1/r)]:
        plus, minus = x + 1e-5*v, x - 1e-5*v
        close((plus/norm(plus) - minus/norm(minus))/2e-5, gain*v)


def cubic():
    x, y, z = np.array(list(product((-1, 1), repeat=3))).T
    g = x*y*z
    for a in [.01, .1, 1, 2]:
        t = a*(x+y+z)
        close(np.mean(g*np.tanh(t)), (tanh(3*a)-3*tanh(a))/4)
        close(np.mean(g*t*expit(t)), 0)
        gated = a*(y + z)
        close(np.mean(g*x*gated*expit(gated)), a*tanh(a)/2)


def gaussian_gate():
    # Integrate a two-coordinate model directly, then condition on one
    # coordinate. Use a nonzero gate-parent overlap in the comparison.
    x, w = np.polynomial.hermite.hermgauss(96)
    x, w = sqrt(2)*x, w/sqrt(pi)
    silu = x*expit(x)
    c2 = (w*silu) @ (x*x - 1)
    d4 = (w*silu) @ (x**4 - 6*x*x + 3)
    assert abs(c2 - .35084544) < 5e-9 and abs(d4 + .18520596) < 5e-9
    for z, h in [(.4, -.6), (.5, .25), (0., .8), (1., 1.)]:
        a, b = sqrt(1-z*z), sqrt(1-h*h)
        alpha = z*h + a*b
        y = z*x[:, None] + a*x
        u = h*x[:, None] + b*x
        conditional = ((y**3-3*y)*u) @ w
        close(w @ (conditional*silu), 3*c2*alpha*z*z + d4*h*z**3)
        expected = 3*alpha*z*z*(x*x-1) + h*z**3*(x**4 - 6*x*x + 3)
        assert_allclose(conditional, expected, atol=1e-10)
    assert round(log(100)/(6*c2*.7), 3) == 3.125


def growth():
    a, b, seed = 2., .5, 1e-8
    c = lambda v, t: v/(1 + (v/seed - 1)*exp(-2*v*t))
    t = log(a/seed-1)/(2*a)
    close(c(a, t), a/2)
    q = b/a
    close(c(b, t), b/(1 + (b/seed-1)*(seed/(a-seed))**q))
    rho = np.array([-.75, 0., .5])
    w = np.array([.3, .6, .1])
    var = lambda x: w @ (x - w @ x)**2
    close(var(a-b*rho), b*b*var(rho))
    close(var(a-b*np.ones(3)), 0)



def rank_loss():
    # 14.1. Solve for all the probabilities, without imposing a pool or
    # normalizing each group separately. For these examples every rival must tie or win.
    for vals, groups in [([.60, .25, .15], [(0, 1, 2)]),
                         ([.58, .32, .10], [(0, 1, 2)]),
                         ([.40, .20, .28, .02, .10], [(0, 1), (2, 3)])]:
        q = np.asarray(vals)
        margins = lambda p: [p[i]-p[g[0]] for g in groups for i in g[1:]]
        for reverse in [False, True]:
            def kl(p):
                return sum(rel_entr(p, q) if reverse else rel_entr(q, p))
            expected = q.copy()
            for g in groups:
                pool = [g[0], g[-1]]
                for i in reversed(g[1:-1]):
                    threshold = (np.exp(np.log(q[pool]).mean()) if reverse else q[pool].mean())
                    if q[i] < threshold:
                        pool.append(i)
                expected[pool] = np.exp(np.log(q[pool]).mean()) if reverse else q[pool].mean()
            z = sum(expected)
            predicted = -log(z) if reverse else kl(expected)
            result = minimize(kl, np.full(len(q), 1/len(q)), method="SLSQP",
                              constraints=[dict(type="eq", fun=lambda p: sum(p)-1),
                                           dict(type="ineq", fun=margins)],
                              bounds=[(1e-10, 1.)]*len(q), options={"ftol": 1e-13})
            assert result.success, result.message
            assert_allclose(result.x, expected/z, atol=2e-7)
            close(result.fun, predicted)


def cyclic_scores():
    # 14.2. Independent of the prefix-sum algorithm, solve the whole linear design.
    for k in range(2, 10):
        eye = np.eye(k)
        center = eye - 1/k
        design = np.block([[center, center], [center, np.roll(center, 1, axis=0)]])
        assert la.matrix_rank(design) == 2*k-2
        decoder = la.pinv(design)[:k]
        scores = design @ np.arange(2*k)**2 + np.repeat([15, -8], k)
        close(decoder @ scores, center @ np.arange(k)**2)
        for i, j in product(range(k), repeat=2):
            h = (i-j) % k
            coeff = decoder[i]-decoder[j]
            bound = 4*h*(k-h)/k
            close(abs(coeff).sum(), bound)
            adversary = decoder @ np.sign(coeff)
            close(adversary[i]-adversary[j], bound)
    # Third order, in seat order. Correct top answer, incorrect scores.
    f, b = np.array([0, 2, -2]), np.array([6, -6, 0])
    predicted = f[[2, 0, 1]] + b
    actual = np.array([4, -2, -2])
    close(predicted, [4, -6, 2])
    assert actual.argmax() == predicted.argmax() and sum(predicted != actual) == 2


def messages():
    # 14.3. Rowwise sharpness for two states.
    for eps in (0, .1, .3, .49):
        a = eps/(1-eps)
        h = np.array([[1-a, a], [0, 1]])
        r = np.array([[1, 0], [eps, 1-eps]])
        close((h @ r).diagonal(), [1-eps]*2)
        close(h.diagonal().min(), 1-eps/(1-eps))
    # 14.4. Enumerate each inverse reader, then compare middle symbols.
    pairs = list(product(range(2), repeat=2))
    counts = Counter()
    for inv in permutations(pairs):
        code = dict(zip(pairs, inv))
        bad = sum(code[a, b][1] != code[b, c][0] for a, b, c in product(range(2), repeat=3))
        counts[bad] += 1
        shared = any(all(code[x, y] == (p[x], p[y]) for x, y in pairs)
                     for p in permutations(range(2)))
        assert (bad == 0) == shared
    assert counts == {0: 2, 4: 20, 8: 2}


def balancing():
    # 15.1. Evaluate on finite data with the required second moment.
    h = np.diag(np.sqrt([3., 1.]))
    erased = np.diag([0., 1.])
    for angle, channel, deletion in [(0, 10, 1), (pi/6, 8.5, 2.25), (pi/4, 8, 4)]:
        c, s = np.cos(angle), np.sin(angle)
        r = np.array([[c, s], [-s, c]])
        bank, reader = r @ h, h @ r.T
        close(reader @ bank, np.diag([3, 1]))
        p, q = bank @ bank.T, reader.T @ reader
        close(p.diagonal() @ q.diagonal(), channel)
        close(p.trace()*q.trace()/2, 8)
        close(la.norm(reader @ erased @ bank)**2, deletion)


def placement():
    # 15.2. Match every direction to a distinct available slot. Compare to
    # the suffix inequalities for three layers with nested coordinate spaces.
    for capacities in product(range(3), repeat=3):
        slots = [j for j, c in enumerate(capacities) for _ in range(c)]
        for release in product(range(3), repeat=3):
            suffix = all(sum(r >= i for r in release) <= sum(capacities[i:]) for i in range(3))
            match = any(all(r <= s for r, s in zip(release, p)) for p in permutations(slots, 3))
            assert suffix == match

    # 15.3. The two rank-one targets have noncommuting Gram matrices.
    x = np.array([[1., 0., 0.]])
    y = np.array([[.6, .8, 0.]])
    a, b = x.T @ x, y.T @ y
    w, v = la.eigh(a-b)
    gram = b + (v*np.maximum(w, 0)) @ v.T
    assert la.matrix_rank(gram) == la.matrix_rank(np.vstack([x, y])) == 2
    close(gram.trace(), 1.8)
    for target in (a, b):
        assert la.eigvalsh(gram-target).min() > -1e-12
    # Independent dual certificate for the trace.
    proj = v[:, w > 0] @ v[:, w > 0].T
    close(np.trace(proj @ a + (np.eye(3)-proj) @ b), gram.trace())


def edits():
    # 15.4. U=span(e1,e2), V=span(e2,e3). Exhaust the coordinate projectors.
    eye = np.eye(3)
    u, v = eye[:, :2], eye[:, 1:]
    for measurement in (eye, eye[[0, 2]]):
        b = la.matrix_rank(measurement[:, 1:2])
        for r in range(4):
            actual = []
            for bits in product(range(2), repeat=3):
                p = np.diag(bits)
                if sum(bits) <= r:
                    error = measurement @ np.hstack(((eye-p) @ u, p @ v))
                    actual.append(la.matrix_rank(error))
            assert min(actual) == max(b, la.matrix_rank(measurement @ u)-r)

    # 15.5. Build the symmetric-operator equations directly from two unfoldings.
    def blocks(t):
        basis = [np.diag([1, 0]), np.diag([0, 1]), np.array([[0, 1], [1, 0]])]
        eqs = []
        for i, j in [(0, 1), (1, 2)]:
            f = np.moveaxis(t, [i, j], [0, 1]).reshape(4, 2)
            g = f @ f.T
            cols = []
            for axis in range(3):
                for x in basis:
                    op = (i == axis)*np.kron(x, np.eye(2)) - (j == axis)*np.kron(np.eye(2), x)
                    cols.append((op @ g).ravel())
            eqs.append(np.column_stack(cols))
        return 9 - la.matrix_rank(np.vstack(eqs))

    t = np.zeros((2, 2, 2))
    t[0, 0, 0] = t[1, 1, 1] = 1
    assert blocks(t) == 2
    t[0, 0, 1] = 1
    assert blocks(t) == 1



def bits():
    # 15.6. Möbius inversion on the cube for the reciprocal function.
    for n in range(1, 8):
        coef = [F(n, 2*n+mask.bit_count()) for mask in range(1 << n)]
        for i in range(n):
            bit = 1 << i
            for mask in range(1 << n):
                if mask & bit:
                    coef[mask] -= coef[mask ^ bit]
        assert all(coef)
        for mask, a in enumerate(coef):
            k = mask.bit_count()
            assert a == F((-1)**k*n*factorial(k)*factorial(2*n-1), factorial(2*n+k))

    # 15.7. Exhaust covers, allowing repeated, overlapping and empty sets.
    for n, d in product(range(1, 5), range(1, 4)):
        q, r = divmod(n, d)
        width = 1+(d-r)*((1 << q)-1)+r*((1 << (q+1))-1)
        subsets = [{j for j in range(1 << n) if j & mask == j} for mask in range(1 << n)]
        costs = []
        for cover in product(range(1 << n), repeat=d):
            if reduce(int.__or__, cover) != (1 << n)-1:
                continue
            size = len(set.union(*(subsets[m] for m in cover)))
            costs.append(size)
            if size == width:
                # A term can be used more than once. Compare the actual
                # down-set to the partition after assigning each bit once.
                seen, blocks = 0, []
                for m in cover:
                    blocks.append(m & ~seen)
                    seen |= m
                assert sorted(m.bit_count() for m in blocks) == [q]*(d-r)+[q+1]*r
                assert set.union(*(subsets[m] for m in blocks)) == set.union(
                    *(subsets[m] for m in cover))
        assert min(costs) == width

    # 15.8. Sum parity times the optimal one-head response over Hamming shells.
    for n, k in product(range(2, 9), (2, 3, 5)):
        gain = F(2**(n-1))
        for j in range(1, n):
            gain *= 1 + F(n, j*(k-1))
        corr = sum((-1)**j*comb(n, j)*F(n-j-k*j, n-j+k*j) for j in range(n+1)) / 2**n
        assert gain*corr == 1
        if (n, k) == (8, 3):
            assert gain == 42240 and 2**(n-1) == 128


def stack():
    # 15.9. Two shears undo each other but the pulled-back readers need
    # different directions. Compare the Gramian to the decomposition.
    v = np.array([1., 0])
    q = np.array([[1., -4], [0, 1]])
    gram = q @ q.T + np.eye(2)
    w = la.solve(gram, v)
    w /= v @ w
    close(w, [1, 2])
    close(w @ gram @ w, 2 + la.norm(w-v)**2 + la.norm(q.T @ w-v)**2)
    close(w @ gram @ w, 10)

    # 15.10. Maximize an exactly horizontal error at unit per-coordinate cost.
    for steps in ([1, -1], [3, -1, -2], [4, -2, 1, -3], [0, 0, 0]):
        s = np.cumsum(steps)
        n = len(s)
        assert s[-1] == 0
        lp = linprog(np.r_[-np.ones(n), s], A_eq=[np.r_[np.zeros(n), np.ones(n)]],
                     b_eq=[0], bounds=(-1, 1))
        assert lp.success
        close(-1/lp.fun, 1/(n + sum(abs(s-np.median(s)))))


@lru_cache(None)
def trees(leaves):
    """Unordered children. Assign the least leaf to the left child."""
    if len(leaves) == 1:
        return (leaves[0],)
    choices = []
    for n in range(len(leaves)-1):
        for left in combinations(leaves[1:], n):
            right = tuple(v for v in leaves[1:] if v not in left)
            choices.extend(product(trees((leaves[0], *left)), trees(right)))
    return tuple(choices)


def tree_cost():
    # 15.11. Obtain cut ranks from the clean table, without a formula for split pairs.
    four = tuple(range(4))
    values = np.array([2*(a == b)*(c == d) for a, b, c, d in product(range(2), repeat=4)])
    values = values.reshape((2,)*4)
    ranks = {}
    for n in range(1, 4):
        for cut in combinations(four, n):
            rest = tuple(i for i in four if i not in cut)
            ranks[cut] = la.matrix_rank(values.transpose(*cut, *rest).reshape(2**n, -1))

    def moment(tree, z):
        if isinstance(tree, int):
            leaves, value = (tree,), 1
        else:
            l, a = moment(tree[0], z)
            r, b = moment(tree[1], z)
            leaves, value = tuple(sorted(l+r)), a*b
        return leaves, value + int(ranks.get(leaves, 0))*z

    assert len(set(trees(four))) == 15
    for z in (F(1, 10), F(1, 2), F(3)):
        vals = {t: moment(t, z)[1] for t in trees(four)}
        balanced = vals[((0, 1), (2, 3))]
        chain = vals[(((0, 1), 2), 3)]
        assert chain - balanced == z*(1-z-4*z*z)
        assert min(vals.values()) == (balanced if z < (sqrt(17)-1)/8 else chain)

    # 15.12. Both clean siblings are supported on their first coordinate.
    # Reading the two inactive coordinates contributes only a product of errors.
    for z in (.1, .5):
        a, b, c, d = sqrt(z)*np.array(list(product((-1, 1), repeat=4))).T
        active = (1+a)*(1+c)
        extra = np.mean((active+b*d-1)**2) - np.mean((active-1)**2)
        close(extra, z*z)

    # 15.13. The stacked scores fit at width two in both examples.
    x = np.diag([1., 2.])
    nuclear = lambda a: la.svd(a, compute_uv=False).sum()
    for y, same in [(-x, True), (np.diag([2., 1.]), False)]:
        stacked = np.vstack([x, y])/sqrt(2)
        assert la.matrix_rank(stacked) == 2
        assert np.array_equal(x.T @ x, y.T @ y) == same
        assert np.isclose(nuclear(stacked), (nuclear(x)+nuclear(y))/2) == same


def commands():
    # 15.14. Linear scalar case. For two commands the alternative shared
    # map below fits within rank one. A third cannot use it.
    eye = np.eye(3)
    commands = [eye + np.outer(e, e) for e in eye]
    wrong = np.diag([2., 2., 1.])
    assert [la.matrix_rank(m-wrong) for m in commands] == [1, 1, 3]
    assert all(la.matrix_rank(m-eye) == 1 for m in commands)
    for diag in product(range(3), repeat=3):
        if all(la.matrix_rank(m-np.diag(diag)) <= 1 for m in commands):
            assert diag == (1, 1, 1)

    # 15.15. Evaluate the attaining examples on all short strings of endpoint
    # values of the auxiliary function. Existence of the updates uses continuity.
    for length in range(2, 7):
        sums, single = [], []
        for word in product((F(0), F(1, 2), F(1)), repeat=length+1):
            err = [(2*(1-x)*y-F(1, 2) if length == 2 else y-x)
                   for x, y in zip(word, word[1:])]
            sums.append(abs(sum(err)))
            single.extend(map(abs, err))
        assert max(sums) == 1
        assert max(single) == (F(3, 2) if length == 2 else 1)

    # 15.16. Read the requested packet with the two extreme weights.
    for n, r in product(range(2, 7), (2, 4, 8)):
        a, b = F(r, r+n-1), F(1, 1+(n-1)*r)
        eta = F(1, 100)
        for wanted, rest in product([-1, 0, 1], repeat=2):
            hi = a*wanted + (1-a)*rest
            lo = b*wanted + (1-b)*rest
            read = ((1-b)*(hi + eta) - (1-a)*(lo - eta))/(a-b)
            assert read - wanted == eta*(2-a-b)/(a-b)
        t = min(1, eta*(2-a-b)/(a-b))
        other = -t*(a+b)/(2-a-b)
        assert abs(other) <= 1
        for w in [a, b, (a+b)/2]:
            assert abs(t*w + (1-w)*other) <= eta


def cells():
    # 15.17. Only graphs satisfying the private-end condition enter this test.
    for n in range(2, 6):
        vertices = range(n+1)
        stars = []
        for graph in combinations(combinations(vertices, 2), n):
            degrees = Counter(u for edge in graph for u in edge)
            if all(min(degrees[u], degrees[v]) == 1 for u, v in graph):
                assert sorted(degrees.values()) == [1]*n+[n]
                stars.append(graph)
        assert len(stars) == n+1

    # 15.18. Three edges in a path. Quantify the effect of using a small offset.
    for delta in (F(1, 2), F(1, 8)):
        errors = []
        for x, a, b, c, s in product((-1, 1), repeat=5):
            u, v = x+delta*b, x-delta*b
            assert (u+v)/2 + s*(u-v)/(2*delta) == x+s*b
            errors.extend([abs(u+s*a-(x+s*a)), abs(v+s*c-(x+s*c))])
        assert max(errors) == delta
        assert delta >= 1/(1+(1+delta)/delta)

    # 15.19. Prefix error -e and next error +e can saturate the factor two.
    for x, inc, eps in product((-2, 0, 1), (-1, 0, 1), (0, F(1, 8))):
        state = x-eps
        after = state + inc + 2*eps
        assert after-x-inc == eps and after-state-inc == 2*eps



def rounding():
    # 16.1. Reflection preserves all nearest sets but breaks this tie rule.
    def near(x):
        codebook = [-1, 0, 1]
        d = min(abs(v-x) for v in codebook)
        return {v for v in codebook if abs(v-x) == d}

    for x in np.arange(-2, 2.01, .125):
        assert near(-x) == {-v for v in near(x)}
    assert max(near(-.5)) != -max(near(.5))
    metric = np.array([[1., .99], [.99, 1.]])
    for t, value in [(-.99, .0199), (0, 1.), (.99, 3.9403)]:
        close([1, t] @ metric @ [1, t], value)
    assert round(4.6586 / 1.0354, 2) == 4.5


def calibration():
    # 17.1. Compare all positive allocations on this grid. The minimizer is included.
    sens = np.array([1., 2., 3.])
    losses = {}
    for i in range(1, 11):
        for j in range(1, 12-i):
            weights = np.array([i, j, 12-i-j])/12
            cost = (sens*sens/weights).sum()
            close(cost-sens.sum()**2, ((sens-weights*sens.sum())**2/weights).sum())
            losses[i, j] = cost
    assert min(losses, key=losses.get) == (2, 4)
    close(min(losses.values()), 36)

    # 17.2. Exhaust a probability lattice with the minimizing tie on it.
    p = np.array([.54, .36, .10])
    qs = np.array([(i, j, 100-i-j) for i in range(1, 99) for j in range(1, 100-i)
                   if i <= max(j, 100-i-j)])/100
    kl = rel_entr(p, qs).sum(1)
    close(qs[kl.argmin()], [.45, .45, .10])
    close(min(kl), p[0]*log(1.2)+p[1]*log(.8))
    assert 30+48 == 78 and 30-48 == -18

    # 17.3. Include every minimizing allocation when the surrogate is tied.
    ratios = []
    for truth, est in product(list(product(range(4), repeat=2)), repeat=2):
        eps = max(abs(x-y) for x, y in zip(truth, est))
        for i, e in enumerate(est):
            if e == min(est) and eps:
                ratios.append(F(truth[i]-min(truth), eps))
    assert max(ratios) == 2


def cache():
    # 19.1. Group key sums directly, then compare with a common continuation.
    a, b = [(0, 2), (1, 6)], [(1, 2), (2, 6)]
    def groups(c, d):
        coeffs = Counter()
        for (k, v), (l, u) in product(c, d):
            coeffs[k+l] += v-u
        return coeffs

    def read(c, q):
        return sum(exp(k*q)*v for k, v in c) / sum(exp(k*q) for k, _ in c)

    assert all(v == 0 for v in groups(a, b).values())
    for q in np.linspace(-2, 2, 21):
        close(read(a, q), read(b, q))
    a.append((0, 0))
    b.append((0, 0))
    assert any(groups(a, b).values())
    close([read(a, log(2)), read(b, log(2))], [14/4, 28/7])


def ridge():
    p = np.array([[.9, .1], [.2, .8], [.6, .4]])
    v = np.array([2., 6.])
    y = np.array([1., 5., 4.])
    for lam in (.1, 1., 2.):
        design = np.vstack([p, sqrt(lam)*np.eye(2)])
        direct = la.lstsq(design, np.r_[y, sqrt(lam)*v], rcond=None)[0]
        close(direct, v + la.solve(p.T @ p+lam*np.eye(2), p.T @ (y-p @ v)))
    # Marginal scores fix the net, but not the number of reversals.
    flips = {121+106-2*i for i in range(107) if 121+106-i <= 179}
    assert (min(flips), max(flips)) == (15, 131)
    assert round(100*(121-106)/179, 2) == 8.38


def memory_limits():
    # 21.1. A cover by the midpoint meets equality. Strict separation forbids it.
    assert max(abs(0-u) for u in [-1, 1]) == 1
    k, gap = 4, log(10)
    m = softmax(gap*np.eye(k), axis=1)
    answers = [m @ values for values in product((-1, 1), repeat=k)]
    distance = min(max(abs(a-b)) for a, b in combinations(answers, 2))
    close(distance, 18/13)
    assert distance > 2-4*3/13  # the original bound is sufficient but loose
    for alphabet in [np.array([[0, 0], [0, 3], [4, 1]]), np.array([[-1], [1]]),
                     np.array([[1, 2, 0], [1, 0, 2], [1, 1, 2]])]:
        delta = min(la.norm(x-y) for x, y in combinations(alphabet, 2))
        for size, ratio in product((2, 3, 4), (1.25, 2., 10.)):
            p = softmax(log(ratio)*np.eye(size), axis=1)
            bank = [p @ np.array(v) for v in product(alphabet, repeat=size)]
            closest = min(max(la.norm(x-y, axis=1)) for x, y in combinations(bank, 2))
            close(closest, delta*(ratio-1)/(ratio+size-1))
    risks = []
    for gap in (1.6, 1.7):
        m = softmax(gap*np.eye(32), axis=1)
        singular = la.svd(m, compute_uv=False)
        close(singular, [1] + [(exp(gap)-1)/(exp(gap)+31)]*31)
        risks.append(la.norm(singular[8:])/sqrt(32))
    assert risks[0] < .1 < risks[1]
    x, u, new = np.array([[1, 0]]), np.array([[0, 0], [3, 4]]), np.array([0, 1])
    close(x @ u, x @ -u)
    close(la.norm(new @ u - new @ -u)/2, 5)


CHECKS = {
    1: [reports], 2: [tables], 3: [pooling], 4: [switches], 5: [errors], 6: [sensors],
    7: [contrasts], 8: [dilations], 9: [shifts], 10: [narrow_hinge], 11: [cubic],
    12: [gaussian_gate], 13: [growth], 14: [rank_loss, cyclic_scores, messages],
    15: [balancing, placement, edits, bits, stack, tree_cost, commands, cells],
    16: [rounding], 17: [calibration], 19: [cache], 20: [ridge], 21: [memory_limits],
}


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python with assertions enabled.")
    for chapter, checks in CHECKS.items():
        for check in checks:
            check()
        print(f"Chapter {chapter:2}  PASS  " + ", ".join(c.__name__ for c in checks))
    print("Run python3 labs/chapter18/check.py for the loop examples.")
