"""Checks for Writes.md and Attention.md. Python 3.10+, standard library."""
from fractions import Fraction as Q
from itertools import combinations
from math import comb, exp, tanh, sqrt, isclose
from random import Random


def coefficients(y):
    """Boolean Mobius transform, vector indexed by integer bit sets."""
    a = y[:]
    n = len(y).bit_length()-1
    assert len(y)==1<<n
    for i in range(n):
        for s in range(1<<n):
            if s & (1<<i):
                a[s] -= a[s^(1<<i)]
    return a


def downward(support):
    out = set()
    for s in support:
        t = s
        while True:
            out.add(t)
            if not t:
                break
            t = (t-1) & s
    return out


def full_width():
    for n in range(1,11):
        y = [Q(n, 2*n+x.bit_count()) for x in range(1<<n)]
        a = coefficients(y)
        for x,v in enumerate(a):
            k = x.bit_count()
            assert v == Q((-1)**k,2*comb(2*n+k,k))
        delta = Q(1,2**(n+1)*comb(3*n,n))
        g = [v-(-1)**x.bit_count()*delta for x,v in enumerate(y)]
        support = {s for s,b in enumerate(coefficients(g)) if b}
        assert len(downward(support)) == 2**n-1
        assert max(abs(v-w) for v,w in zip(g,y)) == delta
        if n <= 6:
            # Independently multiply the two incidence matrices.
            for x in range(1<<n):
                for z in range(1<<n):
                    assert y[x & z] == sum(a[s] for s in range(1<<n)
                                              if x&s == s and z&s == s)
    print('Exact coefficients and first loss for n=1..10, meet factorization through n=6')


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def clique_laws():
    # Check the covariance construction for every simple graph up to five vertices.
    count = 0
    for n in range(2,6):
        pairs = list(combinations(range(n),2))
        for mask in range(1<<len(pairs)):
            count += 1
            b = [[int(i==j) for j in range(n)] for i in range(n)]
            for k,(i,j) in enumerate(pairs):
                b[i][j] = b[j][i] = (mask>>k)&1
            d = 1+2*mask.bit_count()/n
            u = [[1]+[v/d**.25 for v in row] for row in b]
            v = [[1]+[-d**.25*int(i==j) for j in range(n)] for i in range(n)]
            ell = [(dot(x,x)+dot(y,y))/2 for x,y in zip(u,v)]
            assert isclose(sum(ell)/n,1+sqrt(d))
            def vectors(sign):
                return [[(x+sign*y)/sqrt(2*e) for x,y in zip(xx,yy)]
                        for xx,yy,e in zip(u,v,ell)]
            plus,minus = vectors(1),vectors(-1)
            for w in plus+minus:
                assert isclose(dot(w,w),1)
            for i,j in pairs:
                delta = dot(plus[i],plus[j])-dot(minus[i],minus[j])
                assert abs(delta-2*(1-b[i][j])/sqrt(ell[i]*ell[j]))<1e-12
            holes = [(i,j) for i,j in pairs if not b[i][j]]
            total = sum(1/sqrt(ell[i]*ell[j]) for i,j in holes)
            assert total+1e-12 >= len(holes)**2/(len(pairs)*(1+sqrt(d)))
    print(count,'graphs verified numerically for Gaussian construction')


def approximate():
    # Fixed small example of exact writes with a sampled output.
    # The example is for reproducibility. Only the proof gives an asymptotic guarantee.
    n, draws = 14, 1024
    rng = Random(919)
    groups = []
    for _ in range(draws):
        s = 0
        while rng.randrange(3)==0:
            s |= 1<<rng.randrange(n)
        groups.append(s)
    bank = downward(groups)
    # z_s(x) = 1 if all positions in s are zero. A write either keeps the row,
    # sets it to zero or copies another row from the same bank.
    assert all(s & ~(1<<i) in bank for s in bank for i in range(n))
    hist = [0]*(1<<n)
    for s in groups:
        hist[s] += 1
    for i in range(n):
        for s in range(1<<n):
            if s & (1<<i):
                hist[s] += hist[s^(1<<i)]
    worst = max(abs(Q(hist[~x & ((1<<n)-1)],2*draws)-Q(n,2*n+x.bit_count()))
                for x in range(1<<n))
    print('n=14, sampled bank',len(bank),'features, all 16384 states, max error',worst)
    assert worst < Q(1,24) and len(bank) < 1<<n


def attention():
    rng = Random(92)
    for _ in range(200):
        u = rng.uniform(-1,1)
        z,zp = exp(rng.uniform(-5,5)),exp(rng.uniform(-5,5))
        c = sqrt(z*zp)
        def diff(w):
            return abs((z*u+c*w)/(z+c)-(zp*u+c*w)/(zp+c))
        assert abs(max(diff(-1),diff(1))-(1+abs(u))*abs(sqrt(z)-sqrt(zp))/(sqrt(z)+sqrt(zp)))<1e-12
        d,e = 10*rng.random(),2*rng.random()
        r = exp(d/2)
        actual = (r-1+e)/(1+r) - (1-e-r)/(1+r)
        assert abs(actual-(e+(2-e)*tanh(d/4)))<1e-12
    print('200 attained bounds each for single and multiple segments')


if __name__=='__main__':
    full_width()
    clique_laws()
    approximate()
    attention()
