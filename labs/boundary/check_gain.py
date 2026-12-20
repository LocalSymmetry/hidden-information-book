"""Exact certificates for the one-layer lab. Python 3.10+, no packages."""
from fractions import Fraction as Q
from itertools import product
from math import comb, prod
import json

def chi(k):
    return (-1)**k

def rho(n, r):
    return prod(Q(j, j+Q(n, r-1)) for j in range(1,n)) / 2**(n-1)

def h(n, r, k):
    return Q(n-(r+1)*k, n+(r-1)*k)

def interpolate(n, r):
    # Multiply by the common denominator, interpolate, and take residues.
    ps = [Q(1,r-1)+Q(j,n) for j in range(n)]
    zs = [Q(j,n) for j in range(n+1)]
    co = [chi(j)*prod(z+p for p in ps)/prod(z-y for y in zs if y!=z)
          for j,z in enumerate(zs)]
    def R(t):
        return sum(a*prod(t-y for y in zs if y!=z) for z,a in zip(zs,co))
    w = [R(-p)/(p*prod(y-p for y in ps if y!=p)) for p in ps]
    b = sum(co)
    for k,z in enumerate(zs):
        assert b + sum(v*p/(p+z) for p,v in zip(ps,w)) == chi(k)
    return b,w

def verify(n,r):
    N=2**n
    vals=[h(n,r,k) for k in range(n+1)]
    m=[comb(n,k) for k in range(n+1)]
    mean=sum(a*b for a,b in zip(m,vals))/N
    assert mean < 0
    # mode j uses j signed coordinates
    modes=[sum(chi(i)*comb(j,i)*comb(n-j,k)*vals[i+k]
               for i in range(j+1) for k in range(n-j+1))/N for j in range(n+1)]
    assert modes[0]==mean and min(modes[1:])==modes[n]==rho(n,r)
    gain=1/modes[n]
    # As the even shift varies, x xor shift visits its whole parity class.
    for parity in (0,1):
        assert sum(comb(n,k) for k in range(parity,n+1,2))==N//2
        assert gain*(sum(m[k]*vals[k] for k in range(parity,n+1,2))/(N//2)-mean)==chi(parity)
    if n<=7:
        for x in range(N):
            total=sum(vals[(x^t).bit_count()] for t in range(N) if t.bit_count()%2==0)
            assert gain*(total/(N//2)-mean)==chi(x.bit_count())
    b,w=interpolate(n,r)
    cost=sum(map(abs,w))
    assert cost>=gain and (n==2 or cost>gain)
    return dict(optimum=str(gain), example=str(cost), bias=str(b), weights=list(map(str,w)))

def enumerate_heads(n,r):
    # Independent comparison for nonuniform masses, interior increments,
    # reversed orientations via flips, and all endpoint signs of the values.
    xs=list(product([0,1],repeat=n))
    count=tight=0
    best=rho(n,r)
    for a in product([1,2],repeat=n):
        for f in product([1,Q(r+1,2),r],repeat=n):
            coeff=[[Q(0),Q(0)] for _ in a]
            for x in xs:
                w=[z*s**b for z,s,b in zip(a,f,x)]
                d=sum(w)*len(xs)
                for i,b in enumerate(x):
                    coeff[i][b]+=chi(sum(x))*Q(w[i],d)
            for v in product([-1,1],repeat=2*n):
                top=abs(sum(coeff[i][b]*v[2*i+b] for i in range(n) for b in (0,1)))
                assert top<=best
                assert (top==best)==(len(set(a))==1 and min(f)==r and
                                      v[::2]==(v[0],)*n and v[1::2]==(-v[0],)*n)
                count+=1
                tight+=int(top==best)
    return count,tight

def certificates():
    return {f"{n}-{r}":verify(n,r) for n in range(2,10) for r in (2,3,5,9,17)}

if __name__=='__main__':
    if not __debug__:
        raise SystemExit("enable assertions")
    for n in (2,3):
        print(n,"oriented heads, tight",enumerate_heads(n,3))
    data=certificates()
    assert data["8-3"]["optimum"]=="42240"
    print(len(data),"exact pairs. At (8,3)",data["8-3"]["optimum"],data["8-3"]["example"])
    import sys
    if "--json" in sys.argv:
        print(json.dumps(data,separators=(',',':')))
