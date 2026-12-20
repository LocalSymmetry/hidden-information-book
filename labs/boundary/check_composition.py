"""Reproduce Chapter 15, Composition.md. Python 3.10+, NumPy."""
from itertools import combinations
from fractions import Fraction as F
from math import comb
import numpy as np

def walk(increments):
    p = 0
    heights = []
    for d in increments:
        p += d
        heights.append(p)
    if p:
        raise ValueError("expected a closed walk")
    return heights

def witness(increments):
    s = walk(increments)
    L = len(s)
    mid = sorted(s)[L//2-1]
    dev = sum(abs(x-mid) for x in s)
    critical = F(1,1)/(L+dev)
    # At ties choose the signs to obtain zero sum.
    order = sorted(range(L), key=s.__getitem__)
    z = [0]*L
    for j,i in enumerate(order):
        z[i] = 1 if j < L//2 else -1
    assert sum(z)==0 and -sum(x*q for x,q in zip(s,z))==dev
    x,y = 1,0
    for d,e in zip(increments,z):
        x,y = x+d*y-critical,y-critical*e
    assert x==y==0
    return dev,critical

def exhaustive():
    count=0
    for m in range(1,8):
        lo,hi=10**6,-1
        for plus in combinations(range(2*m),m):
            seq=[1 if i in plus else -1 for i in range(2*m)]
            s=walk(seq)
            dev,_=witness(seq)
            assert (dev==m)==(max(s)-min(s)<=2)
            if m>=3:
                assert (dev==(m*m+1)//2)==(max(s)-min(s)==m)
            lo,hi=min(lo,dev),max(hi,dev)
            count+=1
        assert (lo,hi)==(m,(m*m+1)//2)
    assert count==sum(comb(2*m,m) for m in range(1,8))
    print("all signed orders through 14 layers",count)

def check_geometry(seed=1904):
    rng=np.random.default_rng(seed)
    def test(A,H,b,clean):
        L=len(A)
        frames=[]
        C=np.zeros((len(H),len(H)))
        for M,bj in zip(A,b):
            H=M@H
            frames.append(H)
            C=M@C@M.T+bj**2*np.eye(len(H))
        Y=frames[-1]
        W=np.linalg.solve(C,Y)
        D=np.linalg.inv(Y.T@W)
        W=W@D
        J=np.eye(Y.shape[0])
        terms=[]
        matrix=[]
        baseline=np.zeros_like(D)
        for j in reversed(range(L)):
            H=frames[j]
            G=np.linalg.inv(H.T@H)
            R=J.T@W-H@G
            assert np.allclose(R.T@H,0,atol=1e-8,rtol=1e-8)
            baseline+=b[j]**2*G
            terms.append(b[j]**2*(R.T@R))
            matrix.append(b[j]*J)
            J=J@A[j]
        M=np.hstack(matrix)
        assert np.allclose(C,M@M.T,atol=1e-8,rtol=1e-8)
        assert np.allclose(D,baseline+sum(terms),atol=1e-8,rtol=1e-8)
        assert np.allclose(W.T@C@W,D,atol=1e-8,rtol=1e-8)
        # Minimum energy for reaching a prescribed target.
        a=rng.normal(size=Y.shape[1])
        e=np.linalg.lstsq(M,Y@a,rcond=None)[0]
        assert np.isclose(e@e,a@np.linalg.solve(D,a),rtol=1e-8,atol=1e-8)
        if clean:
            assert np.linalg.norm(sum(terms)) < 1e-10
        else:
            assert np.trace(sum(terms))>1e-10
    for _ in range(120):
        dims=rng.integers(4,9,size=7)
        q=[np.linalg.qr(rng.normal(size=(p,p)))[0] for p in dims]
        p=rng.integers(1,4)
        scales=rng.uniform(.4,1.6,size=6)
        for clean in (True,False):
            A=[]
            for j,(d,k) in enumerate(zip(dims,dims[1:])):
                M=rng.normal(size=(k,d))*.18
                M[:p,:p]=np.eye(p)+M[:p,:p]/2
                M[p:,:p]=0.
                if clean:
                    M[:p,p:]=0.
                A.append(q[j+1]@M@q[j].T)
            test(A,q[0][:,:p],scales,clean)
    print("240 varying-width stacks including 120 zero-excess controls")

def curvature():
    for a in (F(1,2),F(1,4),F(1)):
        for k in (1,2,3,4,8,16):
            for fast in (True,False):
                seq=([a,-a,-a,a]*k if fast else [a]*k+[-a]*(2*k)+[a]*k)
                s=walk(seq)
                assert sum(s)==0
                dev,r=witness(seq)
                assert dev==2*k*a*(1 if fast else k)
                cond=1+a*a*(F(1,2) if fast else F(2*k*k+1,6))
                assert 1+sum(x*x for x in s)/(4*k)==cond
                # Independent parameter derivative by symmetric finite differences.
                A=np.array([[[1,float(d)],[0,1]] for d in seq])
                def run(mats):
                    return np.linalg.multi_dot(list(reversed(mats)))
                assert np.allclose(run(A),np.eye(2))
                e=np.array([1.,0.])
                def forward(mats):
                    z=e
                    for M in mats:
                        z=M@z
                    return z
                rows=[]
                for ix in np.ndindex(A.shape):
                    B=A.copy()
                    B[ix]+=1/1024
                    plus=forward(B)
                    B[ix]-=2/1024
                    rows.append((plus-forward(B))*512)
                J=np.stack(rows,axis=1)
                assert np.allclose(J@J.T,np.diag([float(cond)*4*k,4*k]))
                if k==16 and a==F(1,2):
                    print("fast" if fast else "slow","collision",r,"condition",float(cond),"eigenvalues",np.linalg.eigvalsh(J@J.T))
                    assert (r,cond)==((F(1,80),F(9,8)) if fast else (F(1,320),F(179,8)))

if __name__=='__main__':
    if not __debug__:
        raise SystemExit("enable assertions")
    exhaustive()
    check_geometry()
    curvature()
