"""Recalculate the Chapter 18 examples using Python 3.10+ and no packages.

This checks decimal midpoints for teaching. The continuous curvature proof and
outward-rounded loss comparisons live in the linked public research record.
"""
import json
import sys
from math import cosh, exp, fsum, isclose, log
from pathlib import Path
from statistics import fmean

if not __debug__:
    raise RuntimeError("Please run with assertions enabled.")


def check_response(data):
    live = data["signed"]
    assert "".join(live["tokens"]) == live["question"] and len(live["tokens"]) == 18
    assert len(live["reads"]) == len(live["prices"]) == 4
    for k in range(3):
        sums = []
        for i, (read, responses) in enumerate(zip(live["reads"], live["prices"], strict=True)):
            assert len(read) == len(responses[k]) == 18
            terms = [a * p for a, p in zip(read, responses[k], strict=True)]
            sums.append(fsum(terms))
            assert abs(sums[i] - live["by_pass"][k][i]) < 1e-7
            if i == k == 0:
                assert round(terms[-1], 5) == -0.01507 and round(sums[0], 5) == 0.04350
            if i == 3:
                assert not any(terms[:-1])
        assert abs(fsum(sums) - live["slope"][k]) < 1e-7
        if k < 2:
            assert abs(fsum(sums) - live["clamped"][k]) < 1e-6
    # Recover the response after both intervening resets. (I - B) T = I.
    r = data["reset"]
    for i in range(8):
        for j in range(8):
            assert abs(r["T"][i][j] - fsum(r["B"][i][k] * r["T"][k][j] for k in range(8))
                       - int(i == j)) < 1e-7
    assert round(r["T"][6][1], 5) == 0.02609 and round(r["B"][6][1], 5) == 0.01234
    print("Signed contributions at 72 sites and the two resets agree.")


def phi(m):
    return log(2 * cosh(m / 2))


def check_runs(data):
    study = data["composition"]
    groups = len(study["pairs"])
    assert groups == 32 and study["pairs"][0] == [16, 25]
    signs = study["align"]
    assert signs == [1, -1, -1, 1]
    totals, common = [], []
    for run in study["runs"]:
        m = run["margin"]
        assert len(m) == len(run["full_common"]) == 4 * groups
        totals.append([fmean(s * x for s, x in zip(signs, m[i:i+4], strict=True))
                       for i in range(0, len(m), 4)])
        common.append((fmean(map(phi, m)), fmean(run["full_common"])))
    assert len(totals) == 4
    changes = [[b - a for a, b in zip(row, row[1:])] for row in zip(*totals)]
    assert changes[0][0] > 1 / 400 and changes[0][1] < -1 / 400
    assert round(fsum(changes[0]), 7) == 0.0008002
    for col, label in enumerate(["conditional", "full"]):
        shift = common[-1][col] - common[0][col]
        separate = shift + fmean(fsum(map(abs, row)) for row in changes) / 2
        shared = shift + fmean(abs(fsum(row)) for row in changes) / 2
        assert shared < 0 and separate - 1 / (400 * groups) < 0
        if label == "full":
            assert 74.2 < separate * 1e6 < 74.5 and -610 < shared * 1e6 < -609.7
        print(label, "stepwise / one key, millionths of a nat", round(separate*1e6, 3),
              round(shared*1e6, 3))


def check_chord(data):
    knots = data["chord"]["knots"]
    assert len(knots) == 17
    _, q0, m0 = knots[0]
    _, q1, m1 = knots[-1]
    for i, (s, q, m) in enumerate(knots):
        assert s == i / 16 and 0 < q < 1 and 0 < m < 1
        t = (q - q0) / (q1 - q0)
        weight = t * m0 / ((1 - t) * m1 + t * m0)
        mass = (1 - weight) * m0 + weight * m1
        a = (1 - weight) * q0 * m0 + weight * q1 * m1
        assert isclose(a / mass, q, abs_tol=1e-14)
        assert isclose(1 / mass, (1 - t) / m0 + t / m1, abs_tol=1e-14)
        if 0 < s < 1:
            assert mass > m
        if s == 0.5:
            assert round(log(mass / m), 6) == 0.002096 and q > 0.5
            print("Half strength, share, mass before / after, full weight", q, m, mass, weight)


def check_winner(data):
    fit = data["composition"]
    rows = fit["runs"][0]["margin"]
    for name, blocks in [
        ("fit", [rows[i:i+4] for i in range(0, len(rows), 4)]),
        ("main", [r["clean"] for r in data["decisions"]["main"]])
    ]:
        gaps = []
        for row in blocks:
            aligned = [x * fit["align"][i % 4] for i, x in enumerate(row)]
            winner = 1 if fmean(aligned) > 0 else -1
            gaps.append(log(2) - fmean(phi(x) - winner*x/2 for x in aligned))
        assert sum(gap < 0 for gap in gaps) == (7 if name == "fit" else 0)
        if name == "main":
            assert min(gaps) > 0.026988
        print(name, "groups admitting another strict winner", sum(gap < 0 for gap in gaps))


def check_mass_room(data):
    signs = data["composition"]["align"] * 2
    minimum = []
    for r in data["decisions"]["main"]:
        xs = [x*s for x, s in zip(r["clean"], signs, strict=True)]
        g, h = (exp(-fmean(log(1+exp(-s*x)) for x in xs)) for s in (1, -1))
        assert abs(log(g+h) - (phi(fmean(xs)) - fmean(map(phi, xs)))) < 1e-12
        minimum.append((g+h,r["pair"]))
    levels = [[p for z,p in minimum if 100*z<=r] for r in (100,99,95,90)]
    assert list(map(len,levels)) == [64,38,1,0] and levels[2] == [[25,36]]
    assert all(abs(z-round(z,3)) > 5e-6 for z,_ in minimum)
    print("Feasible main pairs at 100%, 99%, 95%, 90% retention", list(map(len,levels)))


def check_choices(data):
    sets = data["decisions"]
    for key, figures in dict(fit=(17, 32), reserve=(29, 32), main=(43, 64),
                             wording=(0, 16), digits=(3, 16)).items():
        pairs = sets[key]
        assert len({tuple(g["pair"]) for g in pairs}) == len(pairs)
        for pair in pairs:
            lo, hi = pair["worst"]
            assert lo <= hi and (hi < 0 or lo > 0)
        assert (sum(g["worst"][1] < 0 for g in pairs), len(pairs)) == figures
    signs = data["composition"]["align"] * 2
    hits = dict(clean=0, last=0, loop=0, switch=0, average=0)
    for g in sets["main"]:
        a, b = g["pair"]
        truth = 1 if a > b else -1
        aligned = [x * s for x, s in zip(g["clean"], signs, strict=True)]
        mean = fmean(aligned)
        assert phi(mean) < fmean(map(phi, aligned))
        candidates = dict(clean=g["clean"], last=g["last"], loop=g["loop"],
                          switch=g["refit"] if g["worst"][1] < 0 else g["last"],
                          average=[s * mean for s in signs])
        for name, row in candidates.items():
            assert len(row) == 8 and all(row)
            hits[name] += sum(truth * s * m > 0 for s, m in zip(signs, row, strict=True))
    assert list(hits.values()) == [297, 434, 444, 453, 512], hits
    print("A/B choices from 64 groups of eight", hits)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("ouro.json")
    record = json.loads(path.read_bytes())
    for test in (check_response, check_runs, check_chord, check_winner, check_mass_room, check_choices):
        test(record)
