"""Replay the frozen source selection with the archived local corpus and tokenizer.

python verify_selection.py raw_5domain_docs.json tokenizer.json
Requires NumPy and tokenizers. No network or saved held-out sequences are used.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent


def digest(data):
    return sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    provenance = json.loads((HERE / "provenance.json").read_bytes())
    plan_bytes = (HERE / "fresh_plan.json").read_text(encoding="utf-8").encode("utf-8")
    assert digest(plan_bytes) == provenance["fresh_plan_sha256"]
    plan = json.loads(plan_bytes)
    raw = args.pool.read_bytes()
    assert digest(raw) == plan["pool_sha256"]
    assert digest(args.tokenizer.read_bytes()) == provenance["hf_sha256"]["tokenizer.json"]
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    domains = ["prose", "scientific", "math", "code", "multilingual"]
    corpus = json.loads(raw)
    texts = [s for docs in corpus.values() for s in docs]
    assert len(texts) == len(set(texts))

    # First reserve the two longest scientific papers, just as in the archive.
    # Then exclude a conservative upper bound on usage in each source pool.
    pool = {}
    for domain in domains:
        documents = corpus[domain]
        excluded = set()
        if domain == "scientific":
            lengths = [len(tokenizer.encode(s).ids) for s in documents]
            excluded = set(sorted(range(len(lengths)), key=lambda i: -lengths[i])[:2])
        indices = [i for i in range(len(documents)) if i not in excluded][35:]
        pool[domain] = sorted((digest(documents[i].encode()), i) for i in indices)

    used = set()
    for split, size, sources in [
        ("long", 8192, [("scientific", 3)]),
        ("short", 1024, [(d, 2) for d in domains]),
    ]:
        expected = []
        for domain, target in sources:
            found = 0
            for h, index in pool[domain]:
                if h in used:
                    continue
                ids = tokenizer.encode(corpus[domain][index]).ids
                if len(ids) < size:
                    continue
                used.add(h)
                tokens = np.asarray(ids[:size], dtype="<i4").tobytes()
                expected.append(dict(domain=domain, index=index, sha256=h,
                                     tokens_i32le_sha256=digest(tokens)))
                found += 1
                if found == target:
                    break
            assert found == target
        assert plan[split] == expected
        print(f"PASS {len(expected)} {split} sequences")


if __name__ == "__main__":
    main()
