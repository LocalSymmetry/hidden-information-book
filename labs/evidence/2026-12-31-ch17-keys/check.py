"""Replay the Chapter 17 key comparisons. Requires Python 3.10+ and NumPy."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NAMES = ["stock", "original", "control", "A", "B", "combined"]
SEED = 1718
DRAWS = 20_000


def contrasts(rows):
    """Contrasts in nats per position. Negative values favor the new setting."""
    stock, original, control, a, b, both = rows
    return {
        "original - stock": original - stock,
        "combined - stock": both - stock,
        "combined - original": both - original,
        "damping at 00": control - original,
        "weighting without shrinkage": a - control,
        "weighting with shrinkage": both - b,
        "shrinkage without weighting": b - control,
        "shrinkage with weighting": both - a,
        "interaction": both - b - a + control,
    }


def audit(data, split, short, long):
    weights = np.array([1023] * short + [8191] * long)
    assert weights.sum() == {"V": 16375, "fresh": 34803}[split]
    records = data[split]
    seq = np.array([records[name]["sequence"] for name in NAMES])
    assert seq.shape == (6, short + long)
    assert np.isfinite(seq).all() and (seq >= 0).all()
    means = seq @ weights / weights.sum()
    print(f"\n{split:5}     pooled    short     long     equal   vs stock")
    for name, row, mean in zip(NAMES, seq, means):
        r = records[name]
        stats = [mean, row[:short].mean(), row[short:].mean()]
        np.testing.assert_allclose(stats, [r["kl"], r["short"], r["long"]],
                                   atol=1e-12, rtol=0)
        assert r["gguf_sha256"] == data["V"][name]["gguf_sha256"]
        print(f"{name:9} {mean:.6f} {stats[1]:.6f} {stats[2]:.6f} "
              f"{row.mean():.6f} {100 * (mean / means[0] - 1):+7.2f}%")

    # Same resampled sequence indices across models. One long text in V
    # implies no variation for that stratum. These are descriptive ranges.
    rng = np.random.default_rng(SEED)
    i = rng.integers(short, size=(DRAWS, short))
    j = short + rng.integers(long, size=(DRAWS, long))
    print("Contrast                           pooled     95% paired range    equal   lower / n")
    for label, d in contrasts(seq).items():
        draws = (1023 * d[i].sum(1) + 8191 * d[j].sum(1)) / weights.sum()
        lo, hi = np.quantile(draws, [.025, .975])
        print(f"{label:32} {d @ weights / weights.sum():+.6f} "
              f"[{lo:+.6f},{hi:+.6f}] {d.mean():+.6f} {int((d < 0).sum())}/{len(d)}")


def main():
    data = json.loads((HERE / "results.json").read_text())
    receipt = json.loads((HERE / "provenance.json").read_text())
    plan = (HERE / "fresh_plan.json").read_text(encoding="utf-8").encode("utf-8")
    assert hashlib.sha256(plan).hexdigest() == receipt["fresh_plan_sha256"]
    docs = json.loads(plan)
    assert docs["pool_sha256"] == receipt["input_sha256"]["raw_5domain_docs.json"]
    assert len(docs["short"]) == 10 and len(docs["long"]) == 3
    assert len({r["sha256"] for r in docs["short"] + docs["long"]}) == 13
    assert len({data["V"][name]["gguf_sha256"] for name in NAMES}) == 6
    assert data["V"]["stock"]["gguf_sha256"] == receipt["gguf_sha256"]["L_IQ2_XS.gguf"]
    for label, r in data["historical"].items():
        assert r["n_scored"] == 16375 and r["b_active_bytes"] == 1348143104
        mean = (8184 * r["short_k_mean"] + 8191 * r["long_k_mean"]) / 16375
        assert abs(r["k_mean"] - mean) < 1e-12
        if label == "stock":
            assert r["k_mean"] == data["V"]["stock"]["kl"]
        print(f"Earlier {label} V KL {mean:.10f}")
    baseline = data["V"]["stock"]["short"]
    for label, kl in [("original", data["V"]["original"]["short"]),
                      ("early diagnostic", data["historical"]["early_diagnostic"]["short_k_mean"]),
                      ("combined", data["V"]["combined"]["short"])]:
        print(f"Short KL, {label} vs stock {100 * (kl / baseline - 1):+.2f}%")
    for name in ["original", "combined"]:
        matches = sum(x == y for x, y in zip(data["V"][name]["key_sha256"],
                                             data["donor_key_sha256"][name], strict=True))
        assert matches == 36
        print(f"{name} keys matching the archived full encoder: {matches}/36")
    for name in NAMES:
        r = data["V"][name]
        assert len(r["key_sha256"]) == 36
        for field in ["rel", "cos"]:
            x = np.array(r[field])
            assert x.shape == (36, 9) and np.isfinite(x).all()
            assert abs(x.mean() - r["t0_" + field]) < 1e-12
        print(f"{name:9} t=0 relative L2 {r['t0_rel']:.6f}  cosine {r['t0_cos']:.6f}")
        if name in ("stock", "original", "A"):
            print(f"  layers 32–35 only: relative L2 {np.mean(r['rel'][32:]):.6f}  "
                  f"cosine {np.mean(r['cos'][32:]):.6f}")
    audit(data, "V", 8, 1)
    audit(data, "fresh", 10, 3)


if __name__ == "__main__":
    main()
