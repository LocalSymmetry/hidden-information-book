"""Small exhaustive checks of the storage and finite-horizon formulas."""
from itertools import product
from math import comb

def width(n,d):
    q,r=divmod(n,d)
    return 1+(d-r)*((1<<q)-1)+r*((2<<q)-1)

def downsets(n):
    # Recurse by splitting on the last bit.
    if not n:
        yield frozenset()
        yield frozenset({0})
        return
    small=list(downsets(n-1))
    for lo in small:
        for hi in small:
            if hi<=lo:
                yield lo|{s+(1<<(n-1)) for s in hi}

def weighted(c,d):
    p=[0]
    for x in sorted(c, reverse=True):
        p.append(p[-1]+x)
    a=[0]+[float("inf")]*len(c)
    for _ in range(d):
        a=[min(a[s]+((p[t]-p[s])<<max(0,t-s-1)) for s in range(t+1))
           for t in range(len(c)+1)]
    return a[-1]

def small(n):
    full=(1<<n)-1
    c=[100,2,1,7,0][:n]
    best=[10**6]*(n+2)
    expense=best.copy()
    peak=best.copy()
    families=0
    for f in downsets(n):
        families+=1
        ranks=[sum(bool(s&(1<<i)) for s in f) for i in range(n)]
        cost=sum(x*y for x,y in zip(ranks,c))
        reachable={0}
        for d in range(1,n+2):
            if full not in reachable:
                reachable={a|b for a in reachable for b in f}
            if full in reachable:
                assert len(reachable)==1<<n
                best[d]=min(best[d],len(f))
                expense[d]=min(expense[d],cost)
                peak[d]=min(peak[d],max(ranks))
                if len(f)==width(n,d):
                    blocks=[s for s in f if not any(t!=s and (s&t)==s for t in f)]
                    assert len(blocks)==min(n,d) and sum(s.bit_count() for s in blocks)==n
                    sizes=[s.bit_count() for s in blocks]+[0]*(d-len(blocks))
                    assert max(sizes)-min(sizes)<=1
                    assert all(not (s&t) for s in blocks for t in blocks if s!=t)
    for d in range(1,n+2):
        assert best[d]==width(n,d)
        assert expense[d]==weighted(c,d)
        assert peak[d]==1<<((n-1)//d)
    print("n",n,"downsets",families,"widths",best[1:])
    return families

def char(s,x):
    return (-1)**((s&x).bit_count())

def histories(n):
    count=0
    for h in range(n+1):
        full=(1<<n)-1
        kept=[s for s in range(1<<n) if s.bit_count()>=n-h]
        assert len(kept)==sum(comb(n,k) for k in range(h+1))
        assert all(sum(char(s^t,x) for x in range(1<<n))==((s==t)<<n)
                   for s in kept for t in kept)
        def visit(x,state,t):
            assert all(state[s]==char(s,x) for s in kept if s.bit_count()>=n-h+t)
            if t==h:
                return 1
            visits=0
            for i,b in product(range(n),range(2)):
                a=1<<i
                y=(x&~a)|(b<<i)
                updated={s:state[s] if not (s&a) else (-1)**b*state.get(s^a,0) for s in kept}
                visits+=visit(y,updated,t+1)
            return visits
        for x in range(1<<n):
            count+=visit(x,{s:char(s,x) for s in kept},0)
    return count

if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    assert [small(n) for n in range(1,6)]==[3,6,20,168,7581]
    assert weighted([100]+[1]*5,2)==180
    assert [width(12,1<<i) for i in range(5)]==[4096,127,29,17,13]
    print("initial states and words",sum(histories(n) for n in range(1,5)))
