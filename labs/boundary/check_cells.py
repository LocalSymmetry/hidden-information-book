"""Exact rank witnesses and finite examples for Hidden Information, Chapter 15.

Python 3.10+, standard library. A matrix is a list of rows with rational entries.
Keep small examples: obstruction search enumerates subsets on failure.
"""
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import asinh, sinh, isclose
from random import Random


def subsets(s):
    s = sorted(s)
    for k in range(1, len(s) + 1):
        yield from combinations(s, k)


def union(sets):
    return frozenset().union(*sets)


def rref(rows, m):
    a = [[F(x) for x in row] for row in rows]
    assert all(len(row) == m for row in a)
    piv = []
    for j in range(m):
        i = len(piv)
        k = next((t for t in range(i, len(a)) if a[t][j]), None)
        if k is None:
            continue
        a[i], a[k] = a[k], a[i]
        a[i] = [x / a[i][j] for x in a[i]]
        for t in range(len(a)):
            if t != i and a[t][j]:
                a[t] = [x - a[t][j]*y for x, y in zip(a[t], a[i])]
        piv.append(j)
    return a[:len(piv)], piv


def orth(rows, m):
    a, piv = rref(rows, m)
    result = []
    for j in set(range(m)) - set(piv):
        v = [F(i == j) for i in range(m)]
        for row, i in zip(a, piv):
            v[i] = -row[j]
        result.append(v)
    return result


def plan(m, queries, widths, trials=4, seed=17, samples=997):
    """Return ('matrix', {cell: rows}), ('deficit', (q, T, rank, need)), or
    ('inconclusive', None) after unlucky sampling but no rank obstruction.
    queries[q] is (observation matrix, tuple of cell names).
    """
    rng = Random(seed)
    kernels = {}
    for q, (mat, cells) in enumerate(queries):
        assert len(set(cells)) == len(cells) and all(widths[b] > 0 for b in cells)
        kernels[q] = orth(mat, m)
        assert m - len(kernels[q]) == sum(widths[b] for b in cells)
    w = {b: orth([v for q, (_, cells) in enumerate(queries)
                  if b in cells for v in kernels[q]], m) for b in widths}
    for _ in range(trials):
        rows = {b: [] for b in w}
        for b, space in w.items():
            for _ in range(widths[b]):
                coeff = [rng.randrange(samples) for v in space]
                rows[b].append([sum(c*v[j] for c, v in zip(coeff, space))
                                for j in range(m)])
        for mat, cells in queries:
            sub = [row for b in cells for row in rows[b]]
            if rref(sub, m)[0] != rref(mat, m)[0]:
                break
        else:
            return "matrix", rows
    for q, (_, cells) in enumerate(queries):
        for t in subsets(cells):
            rank = len(rref([v for b in t for v in w[b]], m)[0])
            need = sum(widths[b] for b in t)
            if rank < need:
                return "deficit", (q, t, rank, need)
    return "inconclusive", None


def allowed(n, requests, reads):
    return [frozenset(range(n)).intersection(
        *(a for a, b in zip(requests, reads) if j in b)) for j in range(n)]


def hall(n, requests, reads):
    # For equal-size scalar subsets the intersections are coordinate spaces.
    use = allowed(n, requests, reads)
    return all(len(union(use[j] for j in t)) >= len(t)
               for b in reads for t in subsets(b))


def trees():
    for n in range(2, 6):
        requests = [(0, i+1) for i in range(n)]
        exact = near = total = 0
        for es in combinations(combinations(range(n+1), 2), n):
            total += 1
            ok = hall(n+1, requests, es)
            assert ok == bool(set.intersection(*map(set, es)))
            cond = all(len(union(t)) > len(t) for t in subsets(es))
            component = {0}
            for _ in range(n):
                component.update(union(e for e in es if component.intersection(e)))
            assert cond == (len(component) == n+1)
            exact += ok
            near += cond
        assert exact == n+1 and near == (n+1)**(n-1)
        print(f"{n} requests, {total} graphs: {exact} exact, {near} arbitrarily close")
    assert not hall(3, [(0, 1), (0, 2)], [(0, 1), (0, 1)])


def covers():
    choices = list(map(frozenset, subsets(range(3))))
    total = feasible = pure = 0
    for family in subsets(choices):
        if len(union(family)) != 3:
            continue
        sig = [{i for i, a in enumerate(family) if j in a} for j in range(3)]
        separate = all(not sig[i] <= sig[j] for i, j in permutations(range(3), 2))
        names = {tuple(frozenset(p[j] for j in a) for a in family)
                 for p in permutations(range(3))}
        for reads in product(*([b for b in choices if len(b) == len(a)] for a in family)):
            total += 1
            ok = hall(3, family, reads)
            assert ok == (reads in names)
            if ok:
                feasible += 1
                isolated = all(len(j) == 1 for j in allowed(3, family, reads))
                assert isolated == separate
                pure += isolated
    print(f"{total} plans on covers of 3 items: {feasible} feasible, {pure} force separation")


def mixtures():
    x, y, z, xy = [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]
    widths = {0: 1, 1: 1, 2: 1}
    for j in range(3):
        result, witness = plan(3, [([x, z], (0, 1)), ([y, z], (1, 2)),
                                   ([(x, y, xy)[j], xy] if j != 2 else [xy, z], (0, 2))], widths)
        assert result == ("matrix" if j < 2 else "deficit")
    print("Common-line obstruction (request, cells, dimension, needed):", witness)
    for reads in product(range(2), repeat=3):
        q = [([v[:2]], (j,)) for v, j in zip([x, y, xy], reads)]
        assert plan(2, q, {0: 1, 1: 1})[0] == "deficit"
    q = [([v[:2]], (j,)) for j, v in enumerate([x, y, xy])]
    assert plan(2, q, widths)[0] == "matrix"
    assert plan(3, [([x, y, z], (0, 1)), ([xy], (1,))], {0: 2, 1: 1})[0] == "matrix"
    assert plan(2, q, widths, samples=1)[0] == "inconclusive"


def paths():
    for delta in [F(1,16), F(1,64), F(1,256)]:
        gain = 1/delta
        eta = F(1,1024)
        worst = [0]*6
        for x, a, b, c, sign in product((-1, 1), repeat=5):
            packet = (a, b, c)
            path = [F(x)]
            for i, v in enumerate(packet):
                path.append(path[-1]+delta*v)
                out = path[i]+sign*(path[i+1]-path[i])/delta
                worst[0] = max(worst[0], abs(out-x-sign*v))
                # Pure star and mixed leaves
                assert x+sign*v == x+sign*((x+v)-x)
            for e, f in product((-eta, eta), repeat=2):
                s, t = x+delta*b+e, x-delta*b+f
                out = (s+t)/2 + sign*(s-t)/(2*delta)
                mid = abs(out-x-sign*b)
                end = abs(s+sign*(a+f)-x-sign*a)
                worst[1] = max(worst[1], mid)
                worst[2] = max(worst[2], end)
                if e == f:
                    worst[3] = max(worst[3], mid)
                worst[4] = max(worst[4], abs(e+sign*f))
                worst[5] = max(worst[5], abs(s-t-2*delta*b)/(2*delta))
        assert worst == [2*delta, gain*eta, delta+2*eta, eta, 2*eta, gain*eta]
        print(f"delta {delta}, middle gain {gain}, separate {worst[1]}, shared {worst[3]}")


def lengths():
    # Hidden state is asinh(x), a nonlinear chart. A one-horizon pass
    # can hide arbitrary constant drift. Our tests compare two stopping times.
    total = 0
    for length, x, drift in product(range(1, 8), range(-4, 5), [-.25, 0, .25]):
        z = asinh(x)
        base = x
        for j in range(length):
            step = (j % 3)-1
            z = asinh(sinh(z)+step+drift)
            base += step
        result = sinh(z)-length*drift
        assert isclose(result, base, abs_tol=1e-9)
        for a in [-1, 0, 1]:
            after = sinh(asinh(sinh(z)+a+drift))-length*drift
            assert isclose(after-base-a, drift, abs_tol=1e-9)
            before_bias, after_bias = result-drift/2, after-drift/2
            assert isclose(abs(before_bias-base), abs(drift)/2, abs_tol=1e-9)
            assert isclose(abs(after_bias-base-a), abs(drift)/2, abs_tol=1e-9)
            tail = z
            for k in range(1, 6):
                tail = asinh(sinh(tail)+a+drift)
                prediction = sinh(tail)-(length+0.5)*drift
                assert isclose(abs(prediction-base-k*a), (2*k-1)*abs(drift)/2, abs_tol=1e-9)
            total += 1
    print(f"{total} comparisons of consecutive stopping times")


if __name__ == "__main__":
    trees()
    covers()
    mixtures()
    paths()
    lengths()
