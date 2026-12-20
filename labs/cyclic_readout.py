"""Reproduce Chapter 14's cyclic readout, exact noise bound and paired reward check.
Python 3.10+, standard library. All examples are constructed. No model calls.
"""
from fractions import Fraction as Q
from itertools import permutations
from math import exp, cosh, sinh, isclose

def decode(x, y):
    """x, y are logits in ORIGINAL CONTENT order. In y, i occupied slot i-1."""
    k = len(x)
    assert len(y) == k and k >= 2
    d = [a-b for a, b in zip(x, y)]
    mean = sum(d, Q(0))/k
    b = [0]
    for i in range(1, k):
        b.append(b[-1] + d[i] - mean)
    f = [a-c for a,c in zip(x,b)]
    return [u-sum(f, Q(0))/k for u in f]

def check_noise():
    count = 0
    for k in range(2, 13):
        cols = []
        for u in range(2*k):
            z = [int(i == u) for i in range(2*k)]
            cols.append(decode(z[:k], z[k:]))
        for i,j in permutations(range(k),2):
            h = (i-j) % k
            norm = Q(4*h*(k-h),k)
            coeff = [c[i]-c[j] for c in cols]
            assert sum(map(abs,coeff)) == norm
            e = [1 if a > 0 else -1 for a in coeff]
            err = decode(e[:k],e[k:])
            assert err[i]-err[j] == norm
            count += 1
    return count

def check_reward():
    count = 0
    for i in range(-20,21):
        s = i/5
        t = exp(s)
        for j in range(-16,17):
            b = j/5
            p,q = [1/(1+exp(-s-u)) for u in (b,-b)]
            dp,dq = p*(1-p), -q*(1-q)
            for w in (0,.25,.5,.75,1):
                direct = (1-w)*(dp+dq)/2+w*(p*dq+q*dp)
                formula = t*sinh(b)*((1-w)-(1+w)*t*t)/(1+2*t*cosh(b)+t*t)**2
                assert isclose(direct,formula,abs_tol=1e-14)
                count += 1
    return count

if __name__ == '__main__':
    x = [6,-4,-2]
    second = [8,-8,0]
    y = second[-1:] + second[:-1]
    f = decode(x,y)
    assert f == [0,2,-2]
    assert decode([z+4 for z in x],[z-7 for z in y]) == f
    assert [Q(a+b,2) for a,b in zip(x,y)] == [3,2,-5]
    print('Recovered',list(map(int,f)))
    print(check_noise(),'sharp pairwise bounds verified with rational arithmetic')
    print(check_reward(),'reward derivatives verified numerically')
