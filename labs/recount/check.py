"""Recount three published comparisons with NumPy and SciPy on CPU.

Run python labs/recount/check.py. No model or download is needed. It
1. recovers the sample size behind the register percentages in Chapter 18,
2. adds sign tests and intervals to the MMLU-Pro counts in Chapter 17, and
3. puts intervals on the QuALITY differences in Chapter 20.
It works from saved counts. It cannot check that the model runs were sound.
"""
import json
from math import comb, sqrt
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom

HERE = Path(__file__).parent


def tail(wins, trials):
    """Chance of at least this many heads in fair coin flips."""
    return sum(comb(trials, k) for k in range(wins, trials + 1)) / 2**trials


def sign_test(gains, losses):
    return min(1.0, 2 * tail(max(gains, losses), gains + losses))


def binomial(correct, n, chance):
    """Two-sided exact test. Add every outcome no likelier than this one."""
    p = [comb(n, k) * chance**k * (1 - chance)**(n - k) for k in range(n + 1)]
    return sum(q for q in p if q <= p[correct] * (1 + 1e-9))


def paired(gains, losses, n):
    """Change in accuracy and its exact 95% interval, in points.

    Hold the number of changed answers fixed and bound the share that are gains.
    This interval excludes zero exactly when the sign test falls below 5%.
    """
    changed = gains + losses
    share = beta.ppf([.025, .975], [gains, gains + 1], [losses + 1, losses])
    return 100 * (gains - losses) / n, *(100 * changed * (2 * share - 1) / n)


def registers():
    """Only rounded percentages and p-values survive. Find the counts."""
    printed = [21.1, 15.2, 23.4, 12.1, 9.8, 22.7]
    rows = [("same distribution", 21.1, 15.2, "0.0314"),
            ("new depth", 23.4, 12.1, "7.69e-05"),
            ("new format", 21.1, 9.8, "1.92e-05")]

    def counts(percent, n):
        k = int(percent * n / 100)
        return [j for j in (k, k + 1) if round(100 * j / n, 1) == percent]

    def splits(a, b, p, n):
        """Every division into wins and losses that reproduces the p-value."""
        found = []
        for g in counts(a, n):
            for c in counts(b, n):
                both = np.arange(c + 1)
                q = binom.sf(g - both - 1, g + c - 2 * both, .5)
                found += [(g, c, g - k, c - k, sides) for sides in (1, 2) for k in both
                          if f"{sides * q[k]:.3g}" == p]
        return found

    # A larger n needs more changed answers than the two scores allow.
    # For the first row that happens well before n = 1,000.
    sizes = [n for n in range(1, 1001) if all(counts(v, n) for v in printed)]
    assert sizes[0] == 256
    match = {n: [splits(a, b, p, n) for _, a, b, p in rows] for n in sizes}
    match = {n: m for n, m in match.items() if all(m)}
    assert list(match) == [256] and all(len(m) == 1 for m in match[256])
    n = 256
    print(f"Registers: {n} is the only question count up to 1,000 that reproduces every number")
    found = []
    for (name, *_), [(g, c, wins, losses, sides)] in zip(rows, match[n]):
        assert sides == 1
        found.append(tuple(map(int, (g, c, wins, losses))))
        print(f"  {name:17} G3 {g} B3 {c} | G3 only {wins} B3 only {losses} | "
              f"one-sided {tail(wins, wins + losses):.3g} two-sided {sign_test(wins, losses):.2g} | "
              f"against 20%: G3 {binomial(g, n, .2):.2g} B3 {binomial(c, n, .2):.2g} | "
              f"against 10%: B3 {binomial(c, n, .1):.2g}")
    assert found == [(54, 39, 36, 21), (60, 31, 43, 14), (54, 25, 39, 10)]


def answers():
    """The 500 MMLU-Pro questions in Chapter 17."""
    rows = [("IQ2_XXS stock", 43, 21), ("IQ2_XS stock", 49, 16), ("Q4_K_M stock", 25, 6),
            ("IQ3_XXS stock", 30, 48), ("IQ2_XXS Unsloth", 55, 39), ("IQ3_XXS Unsloth", 29, 23),
            ("Q4_K_M Unsloth", 18, 13), ("Bit allocator", 41, 47)]
    print("MMLU-Pro: change in points, 95% interval, two-sided sign test")
    for name, gains, losses in rows:
        d, low, high = paired(gains, losses, 500)
        assert (low > 0 or high < 0) == (sign_test(gains, losses) < .05)
        print(f"  {name:17} {gains}/{losses} | {d:+.1f} [{low:+.1f}, {high:+.1f}] | p={sign_test(gains, losses):.2g}")
    assert round(sign_test(30, 48), 4) == 0.0535


def quality():
    """The 179 QuALITY questions in Chapter 20. Resample whole articles."""
    data = json.loads((HERE / "quality.json").read_text())
    names = [a for a, n in data["articles"] for _ in range(n)]
    groups = [np.flatnonzero(np.array(names) == a) for a in dict.fromkeys(names)]
    assert len(names) == 179 and len(groups) == 12
    topk = {"Passage 10x": 100, "Passage 20x": 95, "Recent 10x": 94, "Recent 20x": 81}
    rng = np.random.default_rng(179)
    print("QuALITY: correct answers gained out of 179, with 95% intervals")
    for name, run in data["conditions"].items():
        a, b = (np.array([int(x) for x in run[k]]) for k in ("combined", "frozen_rms"))
        by_article = np.array([[(a - b)[g].sum(), len(g)] for g in groups])
        draws = by_article[rng.integers(12, size=(20000, 12))].sum(axis=1)
        low, high = 179 * np.quantile(draws[:, 0] / draws[:, 1], [.025, .975])
        d, k = a.sum() - topk[name], topk[name]
        # TopK was saved as a total. Treat the two scores as separate samples.
        half = 1.96 * sqrt(a.sum() * (1 - a.mean()) + k * (1 - k / 179))
        print(f"  {name:12} against frozen RMS {a.sum() - b.sum():+d} [{low:+.1f}, {high:+.1f}] "
              f"({(a > b).sum()}/{(a < b).sum()}) | against TopK {d:+d} [{d - half:+.1f}, {d + half:+.1f}]")
    # The most favorable pairing for a net gain of six, then one loss.
    print(f"  A net gain of 6: 6/0 gives p={sign_test(6, 0):.3f}, 7/1 gives p={sign_test(7, 1):.3f}")


if __name__ == "__main__":
    registers()
    answers()
    quality()
    print("PASS recount")
