"""Exact branch count for an arbitrary real ring with integer slices.

No packages beyond Python 3.10. The small reference expands the array.
The ring method only uses neighboring double-layer contractions.
"""
from fractions import Fraction
from itertools import product
from random import Random


def eye(n):
    return [[int(i == j) for j in range(n)] for i in range(n)]


def mul(a, b):
    cols = list(zip(*b))
    assert len(a[0]) == len(b)
    return [[sum(x*y for x, y in zip(row, col)) for col in cols] for row in a]


def trace(a):
    return sum(row[i] for i, row in enumerate(a))


def kron(a, b):
    return [[x*y for x in r for y in s] for r in a for s in b]


def add(mats):
    return [[sum(col) for col in zip(*row)] for row in zip(*mats)]


def paired(d):
    return list(product(*(range(i) for i in d)))


def sym(d):
    return [[[int((min(i,j),max(i,j)) == (s,t)) for j in range(d)]
             for i in range(d)] for s in range(d) for t in range(s,d)]


class Eliminate:
    """In increasing column order. The stored rows have bounded width on a path."""
    def __init__(self):
        self.pivot = {}

    def row(self, entries, offset=0):
        row = {i+offset: v for i, v in enumerate(entries) if v}
        while row:
            p = min(row)
            a = Fraction(row[p])
            if p not in self.pivot:
                self.pivot[p] = {i: v/a for i, v in row.items()}
                return
            for i, v in self.pivot[p].items():
                diff = row.get(i,0) - a*v
                if diff:
                    row[i] = diff
                else:
                    row.pop(i, None)


def rank(m):
    e = Eliminate()
    for row in m:
        e.row(row)
    return len(e.pivot)


def pair_grams(cores):
    layers = [[ [kron(a,b) for b in core] for a in core] for core in cores]
    transfer = [add([row[i] for i, row in enumerate(layer)]) for layer in layers]
    pre = [eye(len(transfer[0]))]
    for t in transfer:
        pre.append(mul(pre[-1], t))
    post = [None]*len(pre)
    post[-1] = pre[0]
    for i in reversed(range(len(cores))):
        post[i] = mul(transfer[i], post[i+1])
    for i in range(len(cores)-1):
        # Close the complement of the two sites first.
        outside = mul(post[i+2], pre[i])
        pairs = paired((len(cores[i]), len(cores[i+1])))
        yield [[trace(mul(mul(outside, layers[i][a][c]), layers[i+1][b][d]))
                for c,d in pairs] for a,b in pairs]


def silent(d, gram):
    t = d-rank(gram)
    return t*(t+1)//2


def blocks(cores):
    dims = [len(c) for c in cores]
    assert len(dims) >= 3
    for i,core in enumerate(cores):
        assert all(len(a)==len(core[0]) and all(
            len(row)==len(cores[(i+1)%len(cores)][0]) for row in a) for a in core)
    eq = Eliminate()
    offset = unused = 0
    for i,g in enumerate(pair_grams(cores)):
        a,b = dims[i:i+2]
        if i == 0:
            if trace(g) == 0:
                return 0
            left = [[sum(g[r*b+k][s*b+k] for k in range(b))
                     for s in range(a)] for r in range(a)]
            unused += silent(a,left)
        right = [[sum(g[k*b+r][k*b+s] for k in range(a))
                  for s in range(b)] for r in range(b)]
        unused += silent(b,right)
        # D g = 0 iff D F = 0, where g = F F^T is the two-site Gram.
        columns = [mul(kron(m,eye(b)),g) for m in sym(a)]
        columns += [mul(kron(eye(a),[[-x for x in row] for row in m]),g)
                    for m in sym(b)]
        for r,s in product(range(a*b),repeat=2):
            eq.row([col[r][s] for col in columns],offset)
        offset += a*(a+1)//2
    return offset + b*(b+1)//2 - len(eq.pivot) - unused


def reference(cores):
    """Independently impose all equalities on the expanded array, anchored at 0."""
    dims = [len(c) for c in cores]
    t = {}
    for s in paired(dims):
        a = eye(len(cores[0][0]))
        for i,j in enumerate(s):
            a = mul(a,cores[i][j])
        t[s] = trace(a)
    if not any(t.values()):
        return 0
    def sl(i,z,s):
        return t[s[:i]+(z,)+s[i+1:]]
    basis = [sym(d) for d in dims]
    cols = [(i,m) for i,bs in enumerate(basis) for m in bs]
    unused = 0
    for i,d in enumerate(dims):
        unused += silent(d,[[sl(i,z,s) for s in t if s[i]==0] for z in range(d)])
    eq = Eliminate()
    for s in t:
        actions = [sum(v*sl(i,z,s) for z,v in enumerate(m[s[i]])) for i,m in cols]
        for k in range(1,len(dims)):
            eq.row([v*((i==0)-(i==k)) for v,(i,_) in zip(actions,cols)])
    return len(cols)-len(eq.pivot)-unused


def check():
    shear = [[[1,1],[0,1]],[[1,0],[-1,1]]]
    copy = [[[1,0],[0,0]],[[0,0],[0,1]]]
    off = [[[0,1],[0,0]],[[0,0],[1,0]]]
    cases = [([shear]*3,2),([copy]*3,2),([copy,copy,off],0),
             ([copy,copy,[copy[0],off[0]]],1),([shear]*6,1)]
    assert [trace(mul(mul(a,b),c)) for a,b,c in product(shear, repeat=3)] == [2]+[0]*6+[2]
    for ring,want in cases:
        assert reference(ring)==blocks(ring)==want
    rng = Random(4414)
    for trial in range(60):
        n = 3+trial%4
        bonds = [rng.randint(1,3) for _ in range(n)]
        ring = [[[[rng.randrange(-1,2) for _ in range(bonds[(i+1)%n])]
                  for _ in range(bonds[i])] for _ in range(rng.randint(1,3))] for i in range(n)]
        assert blocks(ring)==reference(ring), trial
    print('65 exact checks against expansion passed, including cancellation and unused directions')
    assert blocks([copy]*100)==2 and blocks([shear]*100)==1
    print('100-site binary rings, two and one blocks respectively, without expansion')


if __name__ == '__main__':
    check()
