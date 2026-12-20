"""Read compact observations. No inference, network or third-party packages."""
from pathlib import Path
from fractions import Fraction as F
from itertools import product
import json
import math

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_bytes())


def example():
    # In units of half a row, enumerate all possible recording distributions.
    allocations = [a for a in product(range(3), repeat=3) if sum(a) == 2]
    best = {}
    for rows in product(allocations, repeat=4):
        correct = sum(row[y] for row, y in zip(rows, (0, 1, 0, 2)))
        guess = sum(max(c[0]+c[1], c[2]+c[3]) for c in zip(*rows))
        best[guess] = max(best.get(guess, 0), correct)
    for cap in range(4, 9):
        optimum = max(s for g, s in best.items() if g <= cap)
        assert F(optimum, 8) == min(1, F(cap, 8) + F(1, 4))


def qwen(record):
    q = load("qwen.json")
    w = q["residual_worlds"]
    assert [i for i, *_ in w] == list(range(64))
    assert all(s == min(c, 4+m) for _, c, m, s in w)
    assert [sum(col) for col in list(zip(*w))[1:]] == [512, 164, 420]
    for k, label in enumerate(("exact","trimmed","within_letters")):
        before,after = (q["token_test"][arm][k] for arm in ("self","live"))
        won,lost = q["token_change"][("plain","trim","within")[k]]
        assert [before,after] == record[label] and after-before==won-lost
    assert q["token_change"]["already_trim"]==392
    assert q["token_test"]["-2.5"][:3]==[143,400,480]
    assert q["token_test"]["2.5"][:3]==[369,369,488]
    assert [round(v,3) for v in q["token_change"]["log_gains"]] == [-0.274,0.009,5.718]

    assert q["probe"] == record["candidate_readout"][0] == 175
    swap = q["transfer"]
    assert [swap["total"],swap["n"]] == record["opposite_transfer"] == [0,2048]
    rec = q["recovery"]
    assert all(a+b==t for a,b,t in rec.values())
    assert [rec[k][2] for k in ("natural","zero","cleanmatch","medoid","live")] == [512,6,0,147,143]
    assert record["fresh_recovery_fixed"] == [rec["medoid"][2],512]
    assert record["fresh_recovery_silence"] == [rec["zero"][2],512]
    for key, counts in q["paired"].items():
        first, second = key.split("-")
        assert sum(counts.values()) == 512
        assert counts["both"] + counts["left"] == rec[first][2]
        assert counts["both"] + counts["right"] == rec[second][2]


def glimmer(record):
    g = load("glimmer.json")
    rows = [dict(zip(g["fields"], x, strict=True)) for x in g["rows"]]
    assert len(rows) == record["pairs"] == 144
    good = []
    for i, row in enumerate(rows):
        assert row["family"] == 1 + i//6
        def expected(a, b):
            s = row[a] + row[b]
            return [s-row["c"], s+row["c"]]
        old = expected("a","b")
        new = expected("donor_a","donor_b")
        assert old != new
        good.append({k:row[k]==(old if k=="native" else new) for k in g["fields"][6:]})
        assert row["V"] == row["numerals_V"]
        assert good[-1]["V"] == good[-1]["after_cut_V"]
    counts = [sum(a[k] for a in good) for k in g["fields"][6:]]
    assert counts == [143,41,0,105,0,105,0,105,0]
    assert counts[:5] == [record[k] for k in ("original","keys_and_values","key_only","value_only","adjacent_values")]
    assert sum(a["V"] and not a["KV"] for a in good) == 65
    assert sum(a["KV"] and not a["V"] for a in good) == 1
    assert sum(a["V"]==a["after_cut_V"] for a in rows) == 143
    assert g["original"]["add"] == [144,43,109,40]
    assert g["original"]["mul"] == [144,8,16,6]
    assert g["original"]["wide"] == [18,0,1,3]
    assert [round(s*100,1) for s in g["simultaneous"]] == [31.9,56.9]
    n,k,v,kv = g["margins"]
    assert math.isclose(kv-k-v+n,-60.764232,abs_tol=1e-6)


if __name__ == "__main__":
    a,b = load("summary.json")
    example()
    qwen(a)
    glimmer(b)
    print("Study checks passed for the four-row example, 64 Qwen worlds and 144 Glimmer pairs.")
