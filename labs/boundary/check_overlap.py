"""Reproducible checks for Overlap.md and Channels.md. Python >=3.10, NumPy, SciPy.
No weights, data files or network access are required.
"""
from itertools import combinations, product
from math import prod
from fractions import Fraction
import numpy as np
from scipy.optimize import linprog

def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-8)

def lp(*args,**kwargs):
    obj=linprog(*args,method='highs',**kwargs)
    if not obj.success:raise RuntimeError(obj.message)
    return obj

def carry_columns(direct,local):
    """direct[v,u] is the coefficient from earlier node u to v.
    Each column of local names a distinct primitive, reused on all paths.
    """
    if np.any(np.triu(direct)):raise ValueError('use topological order')
    r=np.array(local,float)
    for v in range(len(r)):
        r[v]+=direct[v,:v]@r[:v]
    return r

def recover(C,B,j):
    """Optimal scalar coefficients and worst error for vector-valued packets.
    Observations = C @ packets + B @ disturbances, one unit ball per row.
    Also returns a zero-observation scalar witness, packets before disturbances.
    """
    F=np.column_stack((C,B))
    h,n=F.shape
    y=np.zeros(n)
    y[j]=1
    # Absolute residual epigraph: variables are reader c and n slack bounds.
    result=lp(np.r_[np.zeros(h),np.ones(n)],np.block([[F.T,-np.eye(n)],[-F.T,-np.eye(n)]]),
              np.r_[y,-y],bounds=[(None,None)]*h+[(0,None)]*n)
    witness=lp(-y,A_eq=F,b_eq=np.zeros(h),bounds=(-1,1))
    c=result.x[:h]
    close(result.fun,-witness.fun)
    close(np.linalg.norm(y-F.T@c,1),result.fun)
    close(F@witness.x,np.zeros(h))
    return result.fun,c,witness.x

def pool_cost(n,R,eta,heads):
    """R = exp(max logit range), eta >= 0, n >= 2. Skip cost excluded."""
    if n<2 or R<1 or heads<1 or eta<0:raise ValueError('invalid budget')
    a=R/(R+n-1)
    b=1/(1+(n-1)*R)
    options=[1.,(1-a+eta)/a]
    if heads>=2 and R>1:options.append(eta*(2-a-b)/(a-b))
    return min(options)

def mixtures(n,R):
    p=np.ones((2,n))
    p[0,0]=R
    p[1,1:]=R
    return p/p.sum(axis=1,keepdims=True)

def graph_checks(rng):
    for i in range(120):
        n=1+i%5
        m=n+5
        D=np.tril(rng.integers(-2,3,(m,m)),-1).astype(float)
        D[:n]=0.
        Q=np.eye(m)
        Q[n:,n:]*=rng.choice([0,.01,.13,.4],size=m-n)
        if i%7==0:D[-1]=D[-2]
        if i%9==0:D[-2:]=0.
        F=carry_columns(D,Q)
        def paths(v):
            return Q[v]+sum((D[v,u]*paths(u) for u in range(v) if D[v,u]),np.zeros(m))
        close(F,np.stack([paths(v) for v in range(m)]))
        recover(F[-2:,:n],F[-2:,n:],i%n)
    print('120 overlapping graphs, explicit paths and both linear programs')

def pool_checks(rng):
    cases=0
    for n,R,e in product([2,3,4,8,16],[1,2,4,16,64],[0,.01,.05,.2,.8,1]):
        P=mixtures(n,R)
        for h in [1,2]:
            loss=pool_cost(n,R,e,h)
            v,c,w=recover(P[:h],e*np.eye(h),0)
            close(v,loss)
            if h==2:
                # Additional fixed legal heads may be arbitrary.
                Q=rng.uniform(1,R,(3,n))
                Q/=Q.sum(axis=1,keepdims=True)
                close(recover(np.vstack((P,Q)),e*np.eye(5),0)[0],loss)
                a,b=P[:,0]
                if R>1:
                    s=max(-1.,(-e-b*loss)/(1-b))
                    assert max(abs(P@np.r_[loss,np.full(n-1,s)]))<=e+1e-9
            cases+=1
    C=mixtures(2,3)
    separate=recover(C,.05*np.eye(2),0)
    shared=recover(C,.05*np.ones((2,1)),0)
    close([separate[0],shared[0]],[.10,.05])
    print(cases,'pool optima, two-path errors',separate[0],shared[0])

def tied_check():
    # Difference constraints for all length-L walks. For each start keep a
    # potential bounding the greatest path sum ending at each node at time k.
    # Upper and lower envelopes start at zero and end at most one.
    for n,L in product(range(2,5),range(2,10)):
        nvar=n*n+2*L*n
        obj=np.zeros(nvar)
        obj[1]=-1
        rows=[]
        for s in [0,1]:
            def k(t,i):return n*n+(s*L+t)*n+i
            for t,i,j in product(range(L),range(n),range(n)):
                row=np.zeros(nvar)
                row[i*n+j]=1-2*s
                if t:row[k(t-1,i)]=1
                row[k(t,j)]=-1
                rows.append(row)
        bounds=[(None,None)]*nvar
        for s,j in product([0,1],range(n)):bounds[k(L-1,j)]=(None,1.)
        close(-lp(obj,rows,np.zeros(len(rows)),bounds=bounds).fun,1.5 if L==2 else 1.)
    for L in range(2,10):
        # Exact telescoping on the two extreme levels of the potential.
        vals=[]
        for w in product([0,1],repeat=L+1):
            vals.append(sum(2*(1-x)*y-.5 if L==2 else y-x for x,y in zip(w,w[1:])))
        close(max(np.abs(vals)),1.)
    print('24 finite walk optimizations and extremal potentials')

def rank(M):
    return int(np.count_nonzero(np.linalg.svd(M,compute_uv=False)>1e-9))

def orth(M):
    return np.linalg.svd(M,full_matrices=False)[0][:,:rank(M)]

def skip_estimate(A,r):
    """Return the identified common linear base given a feasible fit,
    or None if nonunique. Numerical demo with a fixed rank tolerance.
    Feasibility is a premise. An infeasible returned candidate raises.
    """
    for transpose in [False,True]:
        M=[a.T if transpose else a for a in A]
        D=[M[i]-M[j] for i,j in combinations(range(3),2)]
        if any(rank(d)!=2*r for d in D):return None
        if rank(np.hstack(D))!=3*r:continue
        p=[np.eye(len(d))-orth(d)@orth(d).T for d in D]
        S=np.linalg.solve(sum(p),sum(q@M[i] for q,i in zip(p,[0,0,1])))
        if any(rank(a-S)>r for a in M):raise ValueError('infeasible tasks')
        return S.T if transpose else S
    return None

def skip_checks(rng):
    for r in [1,2,3]:
        I=np.eye(3*r)
        S=rng.normal(size=I.shape)
        U=np.split(I,3,axis=1)
        V=[U[0],U[1],U[0]+U[1]]
        for right in [U,V]:
            A=[S+u@v.T for u,v in zip(U,right)]
            close(skip_estimate(A,r),S)
            close(skip_estimate([a.T for a in A],r),S.T)
    # Both triple sums deficient. M+M^T has diagonal -2 and off-diagonal 1.
    # M = [[-1,2],[-1,-1]]. Its inverse is the rank-two shift below.
    X=[[Fraction(-1,3),Fraction(-2,3)],[Fraction(1,3),Fraction(-1,3)]]
    det=lambda B:B[0][0]*B[1][1]-B[1][0]*B[0][1]
    assert det(X)!=0
    W=[(1,0),(0,1),(-1,-1)]
    for w in W:assert det([[X[i][j]+w[i]*w[j] for j in range(2)] for i in range(2)])==0
    A=[np.outer(w,w) for w in W]
    assert all(rank(a-b)==2 for a,b in combinations(A,2)) and skip_estimate(A,1) is None
    for a in [0,1]:
        V=np.array([[1,0],[0,1],[0,a]])
        close(np.eye(2,3)@V,np.eye(2))
        close(np.array([[1,0,0],[0,2,1]])@V,np.diag([1,2+a]))
    print('Common skip reconstruction, exact rank-two ambiguity, two slice traces')

def route_checks(rng):
    for i in range(100):
        n=2+i%6
        P=np.eye(n)
        heavy=np.ones(n)
        for _ in range(1+i%9):
            A=rng.random((n,n))
            A/=A.sum(axis=1,keepdims=True)
            A=.965*np.eye(n)+.035*A
            old=np.argmax(P,axis=0)
            P=A@P
            new=np.argmax(P,axis=0)
            assert len(set(new))==n
            heavy*=A[new,old]
        delta=1-np.min(np.diag(P))
        assert delta<.5 and heavy.min()+1e-9>=(1-2*delta)/(1-delta)
    for u in [.01,.1,.25,.49]:
        t=(1-2*u)/(1-u)
        A=np.array([[1,0],[u,1-u]])
        B=np.array([[t,1-t],[0,1]])
        close(np.diag(B@A),[1-u,1-u])
        for sign in [-1,1]:
            D=np.diag([1,sign])
            close(B@D@D@A,B@A)
    copy=np.array([[1,0],[0,1],[1,0]])
    mix=np.array([[.5,0,.5],[0,1,0]])
    close(mix@copy,np.eye(2))
    # Example of maximal ambiguity at error 1/2.
    H=np.array([[1.,1.],[1.,-1.]])/2
    close(H@H,np.eye(2)/2)
    print('100 routing stacks, sharp edge product, spare coordinate and cube examples')

def prefix_spaces(table):
    """One layer entry per cut. Each block projects the payload to all future outputs."""
    shape=table.shape[:-2]
    result=[]
    for t in range(len(shape)+1):
        blocks={p:table[p].reshape(-1,table.shape[-1])
                for p in product(*(range(k) for k in shape[:t]))}
        r=max(map(rank,blocks.values()))
        basis=orth(np.hstack(list(blocks.values())))
        result.append((r,basis.shape[1],{p:orth(A) for p,A in blocks.items()},basis))
    return result

def encode(v,layer,word,smooth):
    r,R,slices,basis=layer
    if smooth or r==R:return basis.T@v
    dim=slices[word].shape[1]
    z=np.zeros(r+1)
    z[:dim]=slices[word].T@v
    z[-1]=(list(slices).index(word)+1)*np.max(abs(z[:-1]))
    return z

def decode(z,layer,smooth):
    r,R,slices,basis=layer
    if smooth or r==R:return basis@z
    norm=np.max(abs(z[:-1]))
    # A piecewise linear selector, with no external label lookup.
    val=np.zeros(basis.shape[0])
    for k,U in enumerate(slices.values(),1):
        s=U@z[:U.shape[1]]
        slack=2*np.sqrt(r)*abs(z[-1]-k*norm)
        val+=np.maximum(s-slack,0)-np.maximum(-s-slack,0)
    return val

def compose(table,testing):
    shape=table.shape[:-2]
    layers=prefix_spaces(table)
    for controls in product(*(range(k) for k in shape)):
        for smooth,x in product((False,True),testing):
            future=table.reshape(-1,len(x))@x
            virtual=()
            for t,layer in enumerate(layers):
                r,R,slices,_=layer
                if r==R:
                    virtual=next(p for p,U in slices.items() if U.shape[1]==r)
                z=encode(future,layer,virtual,smooth)
                assert len(z)==(R if smooth else r+int(r!=R))
                before=future
                future=decode(z,layer,smooth)
                close(future,before)
                if t<len(shape):
                    future=future.reshape(shape[t],-1)[controls[t]]
                    if not smooth and r!=R:
                        norm=np.max(abs(z[:-1]))
                        label=round(z[-1]/norm) if norm else 1
                        virtual=list(slices)[label-1]
                    virtual=virtual+(controls[t],)
            close(future,table[controls]@x)
    return [(r,R) for r,R,_,_ in layers]

def switched_checks(rng):
    for n in range(2,17):
        t=np.eye(n).reshape(n,n,1,1)
        assert compose(t,[np.array([0.]),np.array([-1.25])])[1]==(1,n)
    for i in range(50):
        t=rng.integers(-2,3,(2,3,2,2,3)).astype(float)
        if i%3==0:t[1]=t[0]
        if i%5==0:t[:,2]=0.
        if i%7==0:t[0,0,:,1]=t[0,0,:,0]
        if i%11==0:t[:]=0.
        compose(t,[np.zeros(3),rng.normal(size=3)])
    for k,d in product((1,2,4),(1,2,3)):
        U=np.eye((k+1)*d).reshape(k+1,d,-1)
        tasks=[U[0]+sgn*U[i] for i in range(1,k+1) for sgn in (1,-1)]
        assert rank(np.vstack(tasks))==(k+1)*d
        for i in range(1,k+1):
            assert rank(np.vstack(tasks[2*i-2:2*i]))==2*d
        assert all(rank(a)==d for a in tasks)
    print('15 delayed addresses, 50 switched tables including zero cuts, signed retrieval ranks')

def nonlinear_checks():
    # Global common-mode error and one unobserved mixed term.
    for x,y in product([-1.,0.,1.],repeat=2):
        close((x+y+x-y)/2,x)
        close((x+y-(x-y))/2,y)
        close(2*x+2*y-y,2*x+y)
        close(2*x+2*y-x,x+2*y)
    f=lambda x,a,b:x+a*b
    assert f(0,1,1)!=f(f(0,1,0),0,1)
    # Exact single-coordinate distance example at the nonlinear routing limit.
    for eps in [.01,.12,.23,.45]:
        peak=drift=0.
        for x,y in product(np.linspace(-1,1,35),repeat=2):
            u=np.clip(x,-2+2*eps-y,2-2*eps-y)
            z=np.clip((u+y)/2,u-eps,u+eps)
            peak=max(peak,abs(x-z))
            drift=max(drift,abs(x-u))
        close([peak,drift],[eps,2*eps])
    print('Signed recovery, two-command ambiguity, delayed interaction and sharp cube displacement')

if __name__=='__main__':
    rng=np.random.default_rng(79)
    graph_checks(rng)
    pool_checks(rng)
    tied_check()
    skip_checks(rng)
    route_checks(rng)
    switched_checks(rng)
    nonlinear_checks()
