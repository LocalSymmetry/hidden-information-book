"""Build a linear bank for two readers. NumPy only. All arrays use float64.

T has outputs in rows and input coordinates (or examples) in columns.
The metric is Euclidean in these coordinates. For a population covariance
metric, transform the targets into whitened coordinates first.
"""
import numpy as np


def gram(t):
    x = np.asarray(t, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Each target must be a finite matrix.")
    return x.T @ x


def _spectral(x):
    return np.linalg.eigh((x + x.T) / 2)


def reliable(t1, t2, limits=(1., 1.), tol=1e-12):
    """Minimum-energy exact factorization t_i = decoder_i @ bank.

    limits bound Euclidean operator norms of the two decoders independently.
    Returns the bank, the two decoders and the dual lower bound. The relative
    cutoff applies to Gram eigenvalues. Inspect conditioning for near ties
    at zero. This is intended for small domains or reduced coordinates.
    """
    if len(limits) != 2 or not np.isfinite(limits).all() or min(limits) <= 0:
        raise ValueError("Need two positive gain limits.")
    if not 0 <= tol < 1:
        raise ValueError("Use a relative Gram threshold in [0, 1).")
    a, b = gram(t1) / limits[0]**2, gram(t2) / limits[1]**2
    if a.shape != b.shape or not len(a):
        raise ValueError("Use a common nonempty input domain.")
    s, u = _spectral(a - b)
    pos = np.maximum(s, 0)
    h = b + (u * pos) @ u.T
    lower = float(np.trace(b) + pos.sum())
    lam, v = _spectral(h)
    keep = lam > tol * max(lam[-1], 0.)
    root = np.sqrt(lam[keep])
    f = (v[:, keep] * root).T
    inverse = v[:, keep] / root
    heads = [np.asarray(t) @ inverse for t in (t1, t2)]
    for t, head, cap in zip((t1, t2), heads, limits):
        err = np.linalg.norm(head @ f - t)
        gain = np.linalg.norm(head, 2) if head.size else 0.
        if err > 1e-7 * max(np.linalg.norm(t), 1e-15) or gain > cap * (1 + 1e-6):
            raise ArithmeticError("Unstable factorization. Inspect small singular values.")
    return f, heads, lower


def _balanced_tie(m, d, k, tol):
    """Choose a top-k frame. At a tied cutoff, seek zero slope by rotations."""
    s, v = _spectral(m)
    cut = s[-k]
    high = v[:, s > cut + tol]
    tied = v[:, np.abs(s - cut) <= tol]
    r = k - high.shape[1]
    lam, rot = _spectral(tied.T @ d @ tied)
    tied = tied @ rot
    base = np.sum(high * (d @ high))
    sl = base + lam[:r].sum()
    sh = base + lam[-r:].sum()
    if sl >= 0:
        return np.column_stack((high, tied[:, :r]))
    if sh <= 0:
        return np.column_stack((high, tied[:, -r:]))
    # Move from the smallest r eigenvectors to the largest r. Keep the
    # intersection fixed and rotate each disjoint pair through the same angle.
    n = min(r, tied.shape[1] - r)
    z = np.clip(-sl / (sh - sl), 0, 1)
    mixed = np.sqrt(1 - z)*tied[:, :n] + np.sqrt(z)*tied[:, -n:]
    return np.column_stack((high, tied[:, n:r], mixed))


def fair(t1, t2, k, steps=62):
    """A shared k-dimensional input frame and bounds on worst relative SSE.

    Returns (frame, per-task losses, lower, upper, mixture). The interval
    exposes any unresolved numerical optimization gap. No power restriction.
    """
    a, b = gram(t1), gram(t2)
    if a.shape != b.shape or min(np.trace(a), np.trace(b)) <= 0:
        raise ValueError("Need two nonzero targets on a common domain.")
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= len(a):
        raise ValueError("k must lie between 1 and the domain dimension.")
    a, b = a/np.trace(a), b/np.trace(b)
    lo, hi, dual = 0., 1., 1.
    best = None
    for j in range(steps+2):
        t = float(j) if j < 2 else (lo+hi)/2
        m = t*a+(1-t)*b
        dual = min(dual, float(np.linalg.eigvalsh(m)[-k:].sum()))
        v = _balanced_tie(m, a-b, k, 2e-13)
        ra, rb = [float(np.sum(v * (x @ v))) for x in (a, b)]
        keep = min(ra, rb)
        if best is None or keep > best[0]:
            best = (keep, v, (max(0.,1-ra), max(0.,1-rb)), t)
        if j < 2:
            continue
        if ra > rb:
            hi = t
        else:
            lo = t
    _, v, losses, t = best
    # Allow for roundoff in reporting a bound. This is a numerical check.
    return v, losses, max(0.,1-dual-1e-12), max(losses), t


def checks():
    for seed in range(100):
        rng = np.random.default_rng(7800+seed)
        d = 3 + seed % 8
        x = rng.normal(size=(2, d))
        y = rng.normal(size=(1+seed%3, d))
        if seed == 0:
            y = x[:1]*2
        if seed == 1:
            x, y = np.eye(d)[:1], np.eye(d)[1:2]
        caps = (0.7, 1.4)
        f, heads, lower = reliable(x, y, caps)
        assert abs(np.sum(f*f)-lower) < 1e-8
        assert len(f) == np.linalg.matrix_rank(np.vstack((x, y)), tol=1e-8)
        for head, target, cap in zip(heads, (x,y), caps):
            assert np.linalg.norm(head @ f-target) < 1e-8
            assert np.linalg.norm(head,2) < cap+1e-8
        k = 1+seed % (d-1)
        v, loss, lb, ub, _ = fair(x, y, k)
        assert np.linalg.norm(v.T @ v-np.eye(k)) < 1e-8 and -1e-10 <= ub-lb < 1e-8
        for t, val in zip((x,y), loss):
            assert abs((np.linalg.norm(t-t@v@v.T)/np.linalg.norm(t))**2-val) < 1e-8
    p, q = np.eye(2)[:1], np.eye(2)[1:]
    assert np.allclose(fair(p,q,1)[1], [.5,.5])
    # A third reader breaks the two-reader formula. Uniform mixture gives I/2.
    theta = np.arange(3)*np.pi/3
    signals = np.column_stack((np.cos(theta),np.sin(theta)))
    assert np.allclose(signals.T@signals/3, np.eye(2)/2)
    test = np.arange(600)*np.pi/600
    grid = np.column_stack((np.cos(test),np.sin(test)))
    assert np.isclose(np.max(np.min((grid@signals.T)**2,axis=1)), .25)
    # Two unit targets at 60 degrees cost 1 + sin(60 degrees).
    f, heads, cost = reliable(signals[:1], signals[1:2])
    assert abs(cost-1-np.sqrt(3)/2) < 1e-10
    print("100 paired designs and boundary checks passed.")


if __name__ == "__main__":
    checks()
