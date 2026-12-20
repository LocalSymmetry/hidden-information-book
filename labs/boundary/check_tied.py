"""Optimal homogeneous heads, computed at high precision. No packages."""
from decimal import Decimal as D, localcontext
from math import prod, factorial

def add(*terms):
    out=[D(0)]*max(map(len,terms))
    for p in terms:
        for i,v in enumerate(p):
            out[i]+=v
    return out

def mul(p,q):
    out=[D(0)]*(len(p)+len(q)-1)
    for i,u in enumerate(p):
        for j,v in enumerate(q):
            out[i+j]+=u*v
    return out

def ev(p,x):
    a=D(0)
    for v in reversed(p):
        a=a*x+v
    return a

def root(p,lo,hi):
    neg=ev(p,lo)<0
    assert neg!=(ev(p,hi)<0)
    for _ in range(236):
        mid=(lo+hi)/2
        if (ev(p,mid)<0)==neg:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2

def extremal(z,s):
    # U(X) + i sqrt(1-X^2) V(X). The denominator is Q(sX).
    u,v=[D(1)], [D(0)]
    grid=[]
    for y in z[1:-1]:
        a=s*y
        b=(1-a*a).sqrt()
        f=[-a,D(1)]
        u,v=add(mul(u,f),mul(v,[-b,D(0),b])),add(mul(u,[b]),mul(v,f))
        while not u[-1]:
            u.pop()
        while not v[-1]:
            v.pop()
        if grid:
            grid=[D(-1)]+[root(v,x,y) for x,y in zip(grid,grid[1:])]+[D(1)]
        else:
            grid=[D(-1),D(1)]
    assert len(u)==len(grid)==len(z)-1
    return [c/(s**i) for i,c in enumerate(u)], [s*x for x in reversed(grid)]

def solve(n,kappa):
    with localcontext() as ctx:
        ctx.prec=91
        tol=D('1e-50')
        z=[1-2*D(k)/n for k in range(n+1)]
        s=D(kappa-1)/(kappa+1)
        def Q(t):
            return prod(1-y*t for y in z[1:-1])
        def head(k,t):
            return (z[k]-t)/(1-z[k]*t)
        def dual(p):
            a=[ev(p,D(1))/(2*Q(D(1)))]
            for k,y in enumerate(z[1:-1],1):
                if y:
                    t=1/y
                    a.append(ev(p,t)/((y-t)*prod(1-u*t for u in z[1:-1] if u!=y)))
                else:
                    a.append(-p[-1]/prod(-u for u in z[1:-1] if u))
            a.append(-ev(p,D(-1))/(2*Q(D(-1))))
            assert abs(sum(a))<tol
            return a
        P,nodes=extremal(z,s)
        a=dual(P)
        assert all(v*(-1)**i>0 for i,v in enumerate(a))
        opt=sum(map(abs,a))
        # Positive sum for the norm, independent of the root calculation.
        beta=[(1-s*s*y*y).sqrt() for y in z]
        shortcut=(D(n)/2)**n/(2*s**(n-1))*sum(
            (prod(b+c for b in beta[1:-1])+prod(b-c for b in beta[1:-1]))/
            (factorial(k)*factorial(n-k)) for k,c in enumerate(beta))
        assert abs(opt-shortcut)<tol
        weights=[]
        for i,t in enumerate(nodes):
            assert abs(ev(P,t)/Q(t)-(-1)**i)<tol
            card=[Q(t)]
            for j,y in enumerate(nodes):
                if j!=i:
                    card=mul(card,[-y/(t-y),1/(t-y)])
            lam=dual(card)
            assert all(v*(-1)**(k+i)>0 for k,v in enumerate(lam))
            weights.append(sum(v*(-1)**k for k,v in enumerate(lam)))
        bias=1-sum(weights)
        assert abs(sum(map(abs,weights))-opt)<tol
        for k in range(n+1):
            row=bias+sum(w*head(k,t) for t,w in zip(nodes,weights))
            assert abs(row-(-1)**k)<tol
        for j in range(201):
            t=s*(D(j)/100-1)
            val=sum(v*head(k,t) for k,v in enumerate(a))
            assert abs(val-ev(P,t)/Q(t))<tol and abs(val)<=1+tol
        return dict(gain=str(+opt),poles=[str(+v) for v in nodes],mix=[str(+v) for v in weights],
                    bias=str(+bias))

def table():
    from check_gain import rho
    data={}
    for n in range(2,10):
        for kappa in (2,3,5,9,17):
            v=solve(n,kappa)
            ratio=rho(n,kappa)
            gap=D(v["gain"])*ratio.numerator/ratio.denominator-1
            assert abs(gap)<D("1e-25") if n==2 else gap>0
            data[f"{n}-{kappa}"]=v
    return data

if __name__=='__main__':
    if not __debug__:
        raise SystemExit("enable assertions")
    d=table()
    print("primal and dual numerical checks",len(d))
    print("8 bits, ratio 3",d["8-3"]["gain"])
    print("settings",*[round(D(t),7) for t in d["8-3"]["poles"]])
