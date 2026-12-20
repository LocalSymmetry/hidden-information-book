"""Theorem 18.4. One stored scalar for two score rows. NumPy only.

Input rows use the Euclidean metric. For a table of n examples, divide
both rows by sqrt(n) to interpret the budget as mean squared energy.
"""
import numpy as np


def minimum_cosine(radius, error):
    if not np.isfinite([radius, error]).all() or radius <= 0 or not 0 <= error < 1:
        raise ValueError("Need a positive reach and a relative squared error in [0,1).")
    c = np.sqrt(1 - error)
    return c if radius >= c else 0.5 * (radius + (1-error)/radius)


def build(t1, t2, power, gains, errors):
    """Return (stored row, signed gains), or None if infeasible.

    Roundoff near the angle boundary is handled with small numerical tolerances.
    """
    t = np.asarray([t1, t2], dtype=float)
    gain, err = np.asarray(gains, float), np.asarray(errors, float)
    if t.ndim != 2 or not np.isfinite(t).all() or gain.shape != (2,) or err.shape != (2,):
        raise ValueError("Need two finite score rows and one limit of each kind per row.")
    norms = np.linalg.norm(t, axis=1)
    if not np.isfinite(power) or power <= 0 or min(norms) <= 0:
        raise ValueError("Need positive power and nonzero targets.")
    a, b = t/norms[:,None]
    if a@b < 0:
        b = -b
    # This remains accurate for nearly identical directions.
    theta = 2*np.arctan2(np.linalg.norm(a-b), np.linalg.norm(a+b))
    radii = np.sqrt(power)*gain/norms
    req = np.array([minimum_cosine(r,e) for r,e in zip(radii, err)])
    if req.max() > 1 + 1e-12:
        return None
    angles = np.arccos(np.minimum(req, 1))
    if theta > angles.sum() + 1e-10:
        return None
    # Travel from the first line just far enough to reach the second cap.
    phi = max(0., theta-angles[1])
    if theta < 1e-14:
        u = a
    else:
        u = (np.sin(theta-phi)*a + np.sin(phi)*b)/np.sin(theta)
    f = u/np.linalg.norm(u)*np.sqrt(power)
    w = np.clip(t@f/power, -gain, gain)
    loss = np.sum((t-w[:,None]*f)**2,axis=1)/norms**2
    if np.max(loss-err)>1e-8:
        raise ArithmeticError("Boundary too close for the chosen precision.")
    return f, w


def test():
    x, y = [1.,0.], [.5,np.sqrt(3)/2]
    assert build(x, y, 1, [1,1], [.25,.25]) is not None
    assert build(x, y, .25, [1,1], [.25,.25]) is None
    assert build(x, [-1.,0.], 1, [1,1], [0,0]) is not None
    assert build(x, [0.,1.], 1, [1,1], [.5,.5]) is not None
    assert build(x, [0.,1.], 1, [1,1], [.1,.9]) is not None
    assert build(x, [0.,1.], 1, [1,1], [.1,.89]) is None
    assert build(x, [.6,.8], 9/25, [1,1], [.25,.25]) is None
    f,w = build(x, [.6,.8], 9/20, [1,1], [.25,.25])
    np.testing.assert_allclose(f, [.6,.3])
    np.testing.assert_allclose(w, [1.,1.])
    rng = np.random.default_rng(4501)
    phi = np.arange(65536)*(np.pi/65536)
    grid = np.array([np.cos(phi),np.sin(phi)])
    for _ in range(80):
        targets = rng.normal(size=(2,2))
        gains = rng.uniform(.3,1.7,size=2)
        p = rng.uniform(.1,2.)
        low, high = 0., 1.
        for _ in range(40):
            mid = (low+high)/2
            if build(*targets, p, gains, [mid,mid]) is None:
                low = mid
            else:
                high = mid
        norms = np.linalg.norm(targets,axis=1,keepdims=True)
        cosines = np.abs(targets@grid)/norms
        reached = np.minimum(cosines, np.sqrt(p)*gains[:,None]/norms)
        grid_best = (1+reached**2-2*reached*cosines).max(axis=0).min()
        assert high-1e-7 <= grid_best <= high+6e-5
    print("80 asymmetric checks and eight example and boundary cases passed.")


def digit_followup():
    """Recover the optimal one-channel errors from the original two-row fits."""
    from pathlib import Path
    import json
    data = json.loads(Path(__file__).with_name("digits_results.json").read_text(encoding="utf8"))
    # For unit rows, the two-channel energy in Theorem 15.3 is 1 + sin(theta).
    sine = np.array([r["protected"]["unit_gain_energy"]-1. for r in data["seeds"]])
    assert np.all((0 <= sine) & (sine <= 1 + 1e-10))
    c = np.sqrt((1+np.sqrt(np.maximum(0., 1-sine**2)))/2)
    for power in (1., .25):
        loss = 1-c*c + np.maximum(0., c-np.sqrt(power))**2
        print(f"Energy {power:g}, training score error min/median/max "
              f"{loss.min():.2%} / {np.median(loss):.2%} / {loss.max():.2%}, "
              f"{sum(loss <= .1)}/{len(loss)} within 10%.")


if __name__ == "__main__":
    test()
    digit_followup()
