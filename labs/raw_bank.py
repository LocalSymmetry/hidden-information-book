"""Charge a constrained bank before subtracting the free readout.
Run from this folder. Uses the two-reader constructor in protected_bank.py.
"""
import numpy as np
from protected_bank import reliable


def span(x, tol):
    u,s,_=np.linalg.svd(x,full_matrices=False)
    return u[:,s>tol]


def raw_design(free, available, target1, target2, limits=(1.,1.), tol=1e-10):
    """Examples in columns. Each target includes its free component.
    Return stored channels, decoders, free corrections and minimum raw energy.
    An unrestricted linear correction in the shared free space is essential.
    """
    a=span(free.T,tol)
    b=span(available.T,tol)
    n=len(a)
    r=np.eye(n)-a@a.T
    u,s,vt=np.linalg.svd(r@b,full_matrices=False)
    use=s>tol
    lift=(b@vt[use].T/s[use])@u[:,use].T
    residuals=[t@r for t in (target1,target2)]
    raw=[t@lift.T for t in residuals]
    for x,y in zip(raw,residuals):
        if np.linalg.norm(x@r-y)>tol*max(1.,np.linalg.norm(y)):
            raise ValueError("A target is inaccessible with these raw and free spaces.")
    bank,heads,cost=reliable(*raw,limits=limits)
    extras=[t-w@bank for t,w in zip((target1,target2),heads)]
    if (np.linalg.norm(bank-bank@b@b.T)>1e-7 or
            any(np.linalg.norm(c@r)>1e-7 for c in extras)):
        raise ArithmeticError("Unstable raw lift. Inspect the projection singular values.")
    return bank,heads,extras,cost


if __name__=="__main__":
    e=np.eye(2)
    # Both readers want the second coordinate. Only the sum is accessible.
    f,w,c,cost=raw_design(e[:1],e[:1]+e[1:],e[1:],e[1:])
    assert abs(cost-2)<1e-9 and abs(np.sum(f*f)-2)<1e-9
    assert all(np.allclose(x@f+y,e[1:]) for x,y in zip(w,c))
    for seed in range(50):
        rng=np.random.default_rng(seed)
        # The raw space intersects the free space. The minimum lift drops it.
        basis=np.linalg.qr(rng.normal(size=(8,8)))[0]
        free=basis[:2]
        raw=np.vstack((free[:1],basis[2:6]+rng.normal(size=(4,2))@free))
        targets=[rng.normal(size=(j,5))@raw+rng.normal(size=(j,2))@free for j in (2,3)]
        f,heads,extras,cost=raw_design(free,raw,*targets)
        assert np.allclose(f@free[0],0)
        assert np.isclose(cost,np.sum(f*f))
        for t,w,c in zip(targets,heads,extras):
            assert np.allclose(w@f+c,t) and np.linalg.norm(w,2)<=1+1e-7
    # Incompatible per-reader free spaces invalidate the common width formula.
    common=np.ones((1,2))
    assert np.allclose(common@np.diag([1,0]),e[:1])
    assert np.allclose(common@np.diag([0,1]),e[1:])
    print("Raw energy 2 versus projected energy 1. All 50 lift checks passed.")
