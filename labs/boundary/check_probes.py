"""Small exact controls for Probes.md. Python >=3.10, no model or dependencies."""
from collections import Counter
from itertools import combinations, permutations, product
from math import prod, sqrt, dist
from fractions import Fraction as F

def separating_tests(rows, errors=0):
    """Minimum fixed set of distinct columns, robust to 'errors' substitutions per transcript.
    Return None when even the full panel is inadequate. Exponential in test count.
    """
    assert errors >= 0 and len(rows)>0 and len({len(x) for x in rows})==1
    cols=range(len(rows[0]))
    rivals=[{i for i in cols if x[i]!=y[i]} for x,y in combinations(rows,2)]
    need=2*errors+1
    if any(len(r)<need for r in rivals):
        return None
    for n in range(len(cols)+1):
        for c in combinations(cols,n):
            if all(len(r.intersection(c))>=need for r in rivals):
                return c

S=list(permutations(range(3)))
commands=(((0,1,2),0),((0,1,2),1),((1,0,2),0),((0,2,1),1))
def transcript(a,b):
    return tuple(S[b][bridge[S[a][s]]] for bridge,s in commands)

def switchboard():
    rows=[transcript(a,b) for a,b in product(range(6),repeat=2)]
    counts=[len({r[:j] for r in rows}) for j in range(5)]
    assert counts==[1,3,6,18,36]
    assert set(Counter(r[:3] for r in rows).values())=={2}
    assert separating_tests(rows)==(0,1,2,3)
    assert separating_tests(rows,1) is None
    assert separating_tests([(0,)*3,(1,)*3],1)==(0,1,2)
    print("Possible transcripts",counts)
    def mix(a,b):return (b,a) if max(a,b)<2 else (a,b)
    assert all(mix(*mix(a,b))==(a,b) for a,b in product(range(6),repeat=2))
    # Independent unseen partners and their original partners.
    good=special=ns=single=0
    for a,b,x,y in product(range(6),repeat=4):
        u,v=mix(a,x)[0],mix(b,y)[0]
        single+=u==a
        ok=transcript(*mix(u,v))==transcript(a,b)
        good+=ok
        if {a,b}=={0,1}:
            ns+=1
            special+=ok
    assert F(single,1296)==F(17,18) and F(special,ns)==F(1,36)
    print("Local label, unfamiliar pairs, special pairs",F(single,1296),F(good,1296),F(special,ns))
    train=[w+(sum(w)*-1%6,) for w in product(range(6),repeat=5)]
    assert len(train)==7776
    for i in range(6):
        assert len({w[:i]+w[i+1:] for w in train})==6**5
    # Bound on six-bit error masks, including the two complementary directions per role.
    ratios=[]
    opposite=[]
    for mask in product((0,1),repeat=6):
        def count(delta):
            return sum(mask[i] or mask[(i+delta)%6] for i in range(6))
        assert count(2)<=2*count(1)
        if count(1):
            ratios.append(F(count(2),count(1)))
            opposite.append(F(count(3),count(1)))
    assert max(ratios)==F(4,3) and max(opposite)==F(3,2)
    print("Largest cycle-to-distance-two error ratio",max(ratios))

def sharpness():
    for n in range(2,9):
        def swap(x,y):return (y,x) if {x,y}=={0,1} else (x,y)
        fails=0
        for a,b,c in product(range(n),repeat=3):
            t=a,b,c,(a+b-c)%n
            z=tuple(1-x for x in t) if t in ((0,1,0,1),(1,0,1,0)) else t
            for i in range(4):
                for j in ((i-1)%4,(i+1)%4):
                    fails+=swap(z[i],z[j])!=(t[i],t[j])
        assert F(fails,8*n**3)==F(2*(n-1),n**3)
    fails=[0,0]
    triples=[]
    for a,b in product(range(6),repeat=2):
        x=[a,b]
        for _ in range(4):x.append((x[-1]-x[-2])%6)
        triples.append(x[:3])
        z=[(-v)%6 for v in x] if all(v%2==0 for v in x) else x
        for i,delta in enumerate((1,3)):
            for j in range(6):
                h=(j+delta)%6
                u,v=z[j],z[h]
                if u%2==v%2==0:u,v=(-u)%6,(-v)%6
                fails[i]+=(u,v)!=(x[j],x[h])
    assert all(len({(t[i],t[j]) for t in triples})==36 for i,j in combinations(range(3),2))
    assert fails==[0,36]
    print("Equality checked at n=2..8. Pairwise uniform example has opposite error 1/6.")

def twins(k):
    signs=(-1,1)
    def parts(h):
        return h[0],prod(h[1:k+1]),prod(h[k+1:])
    def read(h,q,world,clamp=False):
        u,t,v=parts(h)
        direct,d=(t,u-v) if world=='A' else (u,t-v)
        return q*(direct+(0 if clamp else d))
    panel=list(product(signs,repeat=2*k+1))
    natural=[h for h in panel if len(set(parts(h)))==1]
    assert len(natural)==2**(2*k-1)
    assert all(read(h,q,'A')==read(h,q,'B') for h in panel for q in signs)
    def flip(h,j):
        return tuple(-x if i==j else x for i,x in enumerate(h))
    for j in (None,0,k):
        post=[flip(h,j) for h in natural]
        # All maximal k-coordinate marginals uniform implies the same below k.
        for cols in combinations(range(2*k+1),k):
            hist=Counter(tuple(h[c] for c in cols) for h in post)
            assert len(hist)==2**k and len(set(hist.values()))==1
    for h in natural:
        a=h[0]
        for q in signs:
            for j in (0,k):
                h1=flip(h,j)
                assert dist(h,h1)==2
                assert all(read(h1,q,w)==-q*a for w in 'AB')
                assert read(h1,q,'A',True)==-read(h1,q,'B',True)
                assert (read(h1,q,'A',True)==-q*a)==(j==k)
                u,t,v=parts(h1)
                assert (q*t+(u-v)==-q*a)==(q==1 or j==k)
    assert separating_tests([(1,-1),(1,-1)]) is None
    print("Twins with k =",k,"checked on",len(panel),"states")

def controls():
    bits=list(product((-1,1),repeat=2))
    assert all(sum(x*y*(x,y)[j] for x,y in bits)==0 for j in (0,1))
    assert all(r*(r*v)==v for r,v in bits)
    f=lambda a,b:a[0]*b[0]-a[1]*b[1]
    g=lambda a,b:(a[0]-a[1])*(b[0]+b[1])
    p,q=(1,0),(0,1)
    assert all(f(a,a)==g(a,a) for a in product(range(-4,5),repeat=2))
    assert (f(p,q),f(q,p),g(p,q),g(q,p))==(0,0,1,-1)
    for x,dx,s,beta in product(range(-2,3),(-2,1),(-1,1),(-3,0,2)):
        local=5+beta*x
        err=lambda write:x+dx+s*(local+write-beta*(x+dx))-(x+dx+5*s)
        assert err(0)==-s*beta*dx and err(beta*dx)==0

def triangle():
    # A reads cells 1,2. B reads 2,3. C reads 1,3.
    # Rows below are source-to-output products for each path separately.
    add=lambda a,b:tuple(x+y for x,y in zip(a,b))
    def outer(d,r):return tuple(w*x for w in d for x in r)
    norm=lambda a:sqrt(sum(x*x for x in a))
    r=1/sqrt(2)
    for t in range(1,11):
        d=2**(-t)
        u,v,w=(d,0,1),(0,0,1),(0,-d,1)
        A=(outer((1/d,0),u),outer((-1/d,1),v))
        B=(outer((1/d,1),v),outer((-1/d,0),w))
        C=(outer((r/d,.5),u),outer((-r/d,.5),w))
        assert add(*A)==(1,0,0,0,0,1) and add(*B)==(0,1,0,0,0,1)
        # Only C's second row has error. Each path has rank one.
        eps=dist(add(*C),(r,r,0,0,0,1))
        assert abs(eps-d*r)<1e-9
        assert abs(max(map(norm,A))-sqrt(1+d**-2))<1e-9
        assert 1-eps <= (2+sqrt(2))*eps*max(map(norm,A))+1e-9
    # Slack. A reads (x,z) and 0, B reads 0 and (y,z), C both.
    # The shared first cell's contribution to A sees a vector killed by C.
    x,y,z=1,-1,0
    assert (r*(x+y),z)==(0,0) and (x,z)!=(0,0)
    print("Triangle checks passed through delta = 1/1024. Slack invalidates the zero-error inference.")

if __name__=='__main__':
    if not __debug__: raise RuntimeError("Run without -O to enable assertions.")
    switchboard()
    sharpness()
    for k in range(2,6):twins(k)
    controls()
    triangle()
    print("All synthetic checks passed.")
