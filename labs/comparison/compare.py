"""Train small networks to compare two handwritten digits from their difference.

Run python labs/comparison/compare.py /path/to/digits.csv.gz
The input is image A minus image B. The question is whether A shows the larger
digit. Swapping the images negates the input and must reverse the answer.
Data: E. Alpaydin and C. Kaynak, Optical Recognition of Handwritten Digits,
UCI (1998), https://doi.org/10.24432/C50P49 (CC BY 4.0), in the 1,797-image
copy shipped with scikit-learn. No automatic downloads. NumPy on CPU.
Pass --json FILE to save every run.
"""
import argparse
import gzip
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from math import pi

SHA = "09f66e6debdee2cd2b5ae59e0d6abbb73fc2b0e0185d2e1957e9ebb51e23aa22"
STEPS, PAIRS, RATE, SEEDS = 3000, 128, .003, 10
# Name: (activation, hidden widths, bias). Each has about 4,150 weights,
# apart from the straight line and the wide ReLU.
MODELS = {
    "Logistic regression": (None, (), False),
    "ReLU, no bias": ("relu", (64,), False),
    "ReLU, no bias, 256 units": ("relu", (256,), False),
    "SiLU, no bias": ("silu", (64,), False),
    "GELU, no bias": ("gelu", (64,), False),
    "ReLU with biases": ("relu", (64,), True),
    "ReLU, no bias, two layers": ("relu", (48, 22), False),
    "tanh, no bias": ("tanh", (64,), False),
    "SwiGLU, no bias": ("swiglu", (32,), False),
}
STRAIGHT = ("ReLU, no bias", "ReLU, no bias, 256 units", "SiLU, no bias", "GELU, no bias")


def sigmoid(z):
    return .5 * (1 + np.tanh(z / 2))


def curve(kind, z):
    """Return the activation and its derivative."""
    if kind == "relu":
        return np.maximum(z, 0), (z > 0).astype(float)
    if kind == "tanh":
        h = np.tanh(z)
        return h, 1 - h * h
    if kind == "silu":
        s = sigmoid(z)
        return z * s, s + z * s * (1 - s)
    # GELU in its usual tanh form. Its odd part is also exactly z / 2.
    c = np.sqrt(2 / pi)
    t = np.tanh(c * (z + .044715 * z**3))
    return z * (1 + t) / 2, (1 + t) / 2 + z * (1 - t * t) * c * (1 + .134145 * z * z) / 2


def start(rng, kind, widths, bias):
    sizes = (64, *widths, 1)
    params = [[rng.normal(size=(a, b)) / np.sqrt(a), np.zeros(b) if bias else None]
              for a, b in zip(sizes, sizes[1:])]
    if kind == "swiglu":
        params.append([rng.normal(size=(64, widths[0])) / 8, None])
    return params


def forward(x, params, kind):
    """Return the score and what the backward pass needs."""
    if kind == "swiglu":
        (w, _), (v, _), (u, _) = params
        h, slope = curve("silu", x @ w)
        gate = x @ u
        return (h * gate @ v)[:, 0], (h, slope, gate)
    saved = [(x, None)]
    for i, (w, b) in enumerate(params):
        z = saved[-1][0] @ w + (0 if b is None else b)
        saved.append((z, None) if i == len(params) - 1 else curve(kind, z))
    return z[:, 0], saved


def gradient(x, y, params, kind):
    score, saved = forward(x, params, kind)
    e = (-y * sigmoid(-y * score) / len(y))[:, None]
    if kind == "swiglu":
        h, slope, gate = saved
        back = e @ params[1][0].T
        return [[x.T @ (back * gate * slope), None], [(h * gate).T @ e, None], [x.T @ (back * h), None]]
    grads = [None] * len(params)
    for i in range(len(params) - 1, -1, -1):
        grads[i] = [saved[i][0].T @ e, None if params[i][1] is None else e.sum(0)]
        if i:
            e = (e @ params[i][0].T) * saved[i][1]
    return grads


def pairs(rng, y, n):
    """Draw n pairs of images whose digits differ."""
    a, b = rng.integers(len(y), size=(2, 2 * n))
    keep = np.flatnonzero(y[a] != y[b])[:n]
    assert len(keep) == n
    return a[keep], b[keep]


def both_orders(x, y, a, b):
    d, t = x[a] - x[b], np.where(y[a] > y[b], 1., -1.)
    return np.concatenate((d, -d)), np.concatenate((t, -t))


def measure(score, t):
    right = score * t > 0
    n = len(t) // 2
    return dict(loss=float(np.logaddexp(0, -t * score).mean()), accuracy=float(right.mean()),
                both=float((right[:n] & right[n:]).mean()))


def trial(job):
    name, seed, x, y, xt, yt = job
    kind, widths, bias = MODELS[name]
    rng = np.random.default_rng(seed)
    params = start(rng, kind, widths, bias)
    flat = [(i, j) for i, layer in enumerate(params) for j, p in enumerate(layer) if p is not None]
    m, v = ({k: 0. for k in flat} for _ in range(2))
    for step in range(1, STEPS + 1):
        g = gradient(*both_orders(x, y, *pairs(rng, y, PAIRS)), params, kind)
        rate = RATE * .5 * (1 + np.cos(pi * step / STEPS))
        for i, j in flat:
            m[i, j] = .9 * m[i, j] + .1 * g[i][j]
            v[i, j] = .999 * v[i, j] + .001 * g[i][j]**2
            params[i][j] -= rate * m[i, j] / (1 - .9**step) / (np.sqrt(v[i, j] / (1 - .999**step)) + 1e-8)
    # The same held-out pairs for every model and seed.
    d, t = both_orders(xt, yt, *pairs(np.random.default_rng(7), yt, 5000))
    score = forward(d, params, kind)[0]
    out = dict(model=name, seed=seed, weights=sum(params[i][j].size for i, j in flat), **measure(score, t))
    # Fresh pairs of training images show how much is memorized.
    e, s = both_orders(x, y, *pairs(np.random.default_rng(8), y, 5000))
    out["train_loss"] = measure(forward(e, params, kind)[0], s)["loss"]
    if name in STRAIGHT:
        # Remove everything except half of the product of the two weight matrices.
        line = (d @ params[0][0] @ params[1][0])[:, 0] / 2
        odd = (score - np.roll(score, len(t) // 2)) / 2
        assert np.abs(line - odd).max() < 1e-9
        out["line_only"] = measure(line, t)
        assert out["line_only"]["loss"] <= out["loss"] + 1e-12
    return out


def run(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Use the documented scikit-learn file. Compressed bytes differ.")
    with gzip.open(path, "rt") as source:
        data = np.loadtxt(source, delimiter=",")
    # The split used by digits_readouts.py.
    data = data[np.random.default_rng(20261219).permutation(len(data))]
    x, y = data[:, :64] / 16, data[:, 64].astype(int)
    jobs = [(name, seed, x[:1200], y[:1200], x[1200:], y[1200:]) for name in MODELS for seed in range(SEEDS)]
    with ProcessPoolExecutor() as pool:
        runs = list(pool.map(trial, jobs))
    summary = {}
    for name in MODELS:
        rows = [r for r in runs if r["model"] == name]
        summary[name] = {k: float(np.median([r[k] for r in rows]))
                         for k in ("weights", "loss", "accuracy", "both", "train_loss")}
        summary[name]["loss_range"] = [f(r["loss"] for r in rows) for f in (min, max)]
        if name in STRAIGHT:
            summary[name]["line_only_loss"] = float(np.median([r["line_only"]["loss"] for r in rows]))
        s = summary[name]
        print(f"{name:26} loss {s['loss']:.3f} [{s['loss_range'][0]:.3f}, {s['loss_range'][1]:.3f}] | "
              f"right {s['accuracy']:.1%} | right in both orders {s['both']:.1%} | train {s['train_loss']:.3f}"
              + (f" | straight part alone {s['line_only_loss']:.3f}" if name in STRAIGHT else ""))
    return dict(steps=STEPS, seeds=SEEDS, test_pairs=5000, numpy=np.__version__, summary=summary, runs=runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("digits", type=Path)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    result = run(args.digits)
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
