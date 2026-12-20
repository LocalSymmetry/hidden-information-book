"""Reproduce the examples in Selectivity.md. Python >=3.10, NumPy >=1.24."""
from functools import cache, reduce
from fractions import Fraction as F
from itertools import combinations, product
from math import prod, log, sqrt
import numpy as np

def close(a,b,tol=1e-9):
    np.testing.assert_allclose(a,b,rtol=tol,atol=tol)

def psqrt(a):
    v,u=np.linalg.eigh(a)
    assert min(v)>0
    return (u*np.sqrt(v))@u.T

def kron(ms):
    return reduce(np.kron,ms)

def trace_power(k,e,z=1.):
    return z*np.trace(np.linalg.solve(k,e))

def audit():
    # Tree ((a,b),c). Inputs use different marginals. The third coordinate
    # of a is a nuisance. Both third coordinates at the root are clean zero.
    p=[np.array(x) for x in [[.1,.2,.7],[.4,.6],[.65,.35]]]
    a=np.array([[.5,.2,.6],[.6,-.5,.7],[.7,.9,-.4]])
    # Make the nuisance orthogonal to the two task features under p_a.
    a[:,2]-=a[:,:2]@np.linalg.lstsq(np.sqrt(p[0])[:,None]*a[:,:2],
                                     np.sqrt(p[0])*a[:,2],rcond=None)[0]
    b=np.array([[.6,.2],[.3,-.8]])
    c=np.array([[1.,.2,0],[.4,-.6,0]])
    merge=np.zeros((3,3,2))
    merge[0,:2,:]=[[1,.7],[.1,0]]
    merge[1,:2,:]=[[.3,.2],[-.4,1]]
    root=np.array([[1.,.3,0],[.7,-1,0],[0,0,2.]])
    z=[.09,.04,.16,.25] # a,b,c,ab
    ab=np.einsum('ai,bj,kij->abk',a,b,merge)
    task=np.einsum('abi,ij,cj->abc',ab,root,c)
    t=task*np.sqrt(np.einsum('i,j,k->ijk',*p))
    w=[*p,np.kron(p[0],p[1])]
    X=[np.sqrt(u)[:,None]*h for u,h in zip(w,[a,b,c,ab.reshape(-1,3)])]
    # Every antichain, with rows ordered by the listed nodes
    cuts=[(0,),(1,),(2,),(3,),(0,1),(0,2),(1,2),(3,2),(0,1,2)]
    def unfolding(A):
        axes=sum(([(0,),(1,),(2,),(0,1)][i] for i in A),())
        other=tuple(i for i in range(3) if i not in axes)
        return t.transpose(axes+other).reshape(prod(t.shape[i] for i in axes),-1)
    U=[]
    for i in range(4):
        u,s,_=np.linalg.svd(unfolding((i,)),full_matrices=False)
        U.append(u[:,s>1e-12])
    Z=[u.T@x for u,x in zip(U,X)]
    K=[m@m.T for m in Z]
    powers=[1.1*np.sum(x*x) for x in X]
    full=[k*r/np.trace(k) for k,r in zip(K,powers)]
    W=np.einsum('kij,kl->ijl',merge,root)
    def response(A):
        if 3 in A:
            return root.reshape(-1,1) if 2 in A else root@X[2].T
        inputs=[np.eye(len(X[i].T)) if i in A else X[i] for i in range(3)]
        h=np.einsum('ai,bj,ck,ijk->abc',*inputs,W)
        return h.transpose(A+tuple(i for i in range(3) if i not in A)).reshape(
            prod(X[i].shape[1] for i in A),-1)
    def evaluate(metrics):
        ans=0.
        for A in cuts:
            C=kron([U[i].T for i in A])@unfolding(A)
            factor=kron([np.linalg.inv(metrics[i]) for i in A])
            ans+=prod(z[i] for i in A)*np.sum(C*(factor@C))
        return ans
    loss=excess=0.
    for A in cuts:
        D=response(A)
        close(unfolding(A),kron([X[i] for i in A])@D)
        C=kron([U[i].T for i in A])@unfolding(A)
        best=kron([Z[i].T@np.linalg.inv(K[i]) for i in A])@C
        close(np.sum((D-best)*best),0.)
        if len(A)==1:close(best,D)
        weight=prod(z[i] for i in A)
        loss+=weight*np.sum(D*D)
        excess+=weight*np.sum((D-best)**2)
    # Independent exhaustive finite noise signs, no covariance approximation.
    e=np.array(list(product([-1.,1.],repeat=11)))
    ea,eb,ec,el=[x*np.sqrt(v) for x,v in zip(np.split(e,[3,5,8],axis=1),z)]
    direct=0.
    for i,j,k in np.ndindex(task.shape):
        h=np.einsum('ni,nj,kij->nk',a[i]+ea,b[j]+eb,merge)+el
        err=np.sum((h@root)*(c[k]+ec),axis=1)-task[i,j,k]
        direct+=p[0][i]*p[1][j]*p[2][k]*np.mean(err**2)
    norms=[x.T@x+s*np.eye(x.shape[1]) for x,s in zip(X,z)]
    M=merge.reshape(3,-1)
    v=M@np.kron(*norms[:2])@M.T+z[3]*np.eye(3)
    physical=np.sum((root.T@v@root)*norms[2])-np.sum(t*t)
    # Independent canonical upward recursion
    core=U[3].T@np.kron(*U[:2])
    out=U[3].T@unfolding((3,))@U[2]
    def upward(metrics):
        noise=[s*np.linalg.inv(k) for s,k in zip(z,metrics)]
        va,vb,vc=[np.eye(len(n))+n for n in noise[:3]]
        vl=core@np.kron(va,vb)@core.T+noise[3]
        return np.sum((out.T@vl@out)*vc)-np.sum(t*t)
    for ks in (K,full):close(upward(ks),evaluate(ks))
    for value in (physical,loss,evaluate(K)+excess):close(value,direct)
    # Cyclic updates using the exact linear dependence on each inverse.
    def price(ms,i):
        fixed=[np.linalg.inv(m) for m in ms]
        def partial(x):
            inputs=fixed.copy()
            inputs[i]=x
            return sum(prod(z[j] for j in A if j!=i)*np.sum(
                C*(kron([inputs[j] for j in A])@C)) for A in cuts if i in A
                for C in [kron([U[j].T for j in A])@unfolding(A)])
        r=len(ms[i])
        E=np.array([[partial(np.outer(u,v)) for v in np.eye(r)] for u in np.eye(r)])
        return (E+E.T)/2
    opt=full.copy()
    for step in range(100):
        for i in range(4):
            s=psqrt(price(opt,i))
            opt[i]=powers[i]*s/np.trace(s)
        gap=sum(z[i]*(powers[i]*np.linalg.eigvalsh(inv@E@inv)[-1]
                      -np.trace(inv@E)) for i in range(4)
                for inv,E in [(np.linalg.inv(opt[i]),price(opt,i))])
        if gap<1e-11:break
    assert -1e-9<gap<1e-9
    parts=[evaluate(K)-evaluate(full),evaluate(full)-evaluate(opt),excess]
    assert min(parts)>0
    close(direct,evaluate(opt)+sum(parts))
    print('Three leaves, 2048 sign patterns per input. Loss, optimum, three excesses, gap')
    print(direct,evaluate(opt),parts,gap)

def rotation():
    slices=[np.diag([3.,1.]),np.array([[1.,1.],[0.,0.]])]
    def cost(L,R):
        return sum(np.trace((np.eye(2)+np.linalg.inv(L))@t@
                            (np.eye(2)+np.linalg.inv(R))@t.T)-np.sum(t*t) for t in slices)
    def best(E):
        s=psqrt(E)
        return s/np.trace(s)
    def left(V):
        return sum(t@V@t.T for t in slices)
    def right(V):
        return sum(t.T@V@t for t in slices)
    I=np.eye(2)
    L,R=best(left(I)),best(right(I))
    old=cost(L,R)
    for _ in range(50):
        L=best(left(I+np.linalg.inv(R)))
        R=best(right(I+np.linalg.inv(L)))
    gap=0.
    for k,E in [(L,left(I+np.linalg.inv(R))),(R,right(I+np.linalg.inv(L)))]:
        inv=np.linalg.inv(k)
        gap+=np.linalg.eigvalsh(inv@E@inv)[-1]-trace_power(k,E)
    assert abs(L[0,1])>1e-5 and abs(gap)<1e-8 and cost(L,R)<old
    print('Optimal left off-diagonal, loss before/after and certificate',L[0,1],old,cost(L,R),gap)

@cache
def trees(S):
    if len(S)==1:return [S[0]]
    return [(l,r) for A,B in splits(S) for l in trees(A) for r in trees(B)]

def splits(S):
    for i in range(len(S)-1):
        for a in combinations(S[1:],i):
            A=(S[0],)+a
            yield A,tuple(i for i in S if i not in A)

def best_tree(vertices,ranks,z,width=None):
    """Return the optimal loss and a tree for a flat normalized task."""
    @cache
    def solve(S):
        r=0 if S==vertices else ranks[S]
        if width is not None and r>width:return float('inf'),None
        if len(S)==1:return 1+r*z,S[0]
        cost,tree=min(((solve(A)[0]*solve(B)[0],(solve(A)[1],solve(B)[1]))
                       for A,B in splits(S)),key=lambda x:x[0])
        return cost+r*z,tree
    m,t=solve(vertices)
    return (m-1,t) if m!=float('inf') else (m,None)

def leafset(t):
    return (t,) if isinstance(t,int) else tuple(sorted(leafset(t[0])+leafset(t[1])))

def direct(t,ranks,z,root=True):
    r=0 if root else ranks[leafset(t)]
    return (1 if isinstance(t,int) else prod(direct(u,ranks,z,False) for u in t))+r*z

def binary_rank(g):
    g=g.copy()
    i=0
    for col in range(g.shape[1]):
        piv=np.where(g[i:,col])[0]
        if len(piv):
            p=piv[0]+i
            g[[i,p]]=g[[p,i]]
            for j in range(i+1,len(g)):
                if g[j,col]:g[j]^=g[i]
            i+=1
    return i

def graph_checks():
    V=(0,1,2,3)
    all_trees=trees(V)
    assert len(all_trees)==len({str(t) for t in all_trees})==15
    for edges in product(range(2),repeat=6):
        g=np.zeros((4,4),int)
        for bit,(i,j) in zip(edges,combinations(V,2)):g[i,j]=g[j,i]=bit
        t=np.empty((2,)*4)
        for x in np.ndindex(t.shape):
            t[x]=(-1)**(int(np.array(x)@g@np.array(x))//2)/4
        ranks={}
        for size in range(1,4):
            for S in combinations(V,size):
                R=tuple(i for i in V if i not in S)
                r=2**binary_rank(g[np.ix_(S,R)])
                M=t.transpose(S+R).reshape(2**size,-1)
                s=np.linalg.svd(M,compute_uv=False)
                close(s*s,[1/r]*r+[0]*(len(s)-r),1e-10)
                ranks[S]=r
        for z in (F(1,4),F(1,2)):
            scores=[direct(x,ranks,z)-1 for x in all_trees]
            assert best_tree(V,ranks,z)[0]==min(scores)
            if edges==(1,0,0,0,0,1):
                # Equality pairs have the same ranks as the disjoint-edge graph.
                t2=np.zeros_like(t)
                for x in np.ndindex(t.shape):
                    t2[x]=(x[0]==x[1] and x[2]==x[3])*.5
                for S,r in ranks.items():
                    R=tuple(i for i in V if i not in S)
                    M=t2.transpose(S+R).reshape(2**len(S),-1)
                    s=np.linalg.svd(M,compute_uv=False)
                    close(s*s,[1/r]*r+[0]*(len(s)-r))
                A=direct(((0,1),(2,3)),ranks,z)-1
                C=direct((((0,1),2),3),ranks,z)-1
                assert C-A==z*(1-z-4*z*z) and min(scores)==min(A,C)
                assert scores.count(min(scores))==(1 if z<F(1,3) else 4)
                print('Variance, balanced MSE, chain MSE, winning trees',z,A,C,scores.count(min(scores)))
    print('64 graphs, 896 cuts, 15 trees per graph, two noise levels passed')

def pair_moments(m,d,z):
    """Yield moments including the top noise, which is removed at the root."""
    q=1+d*z
    e=q*q+z
    yield e
    for _ in range(2,m+1):
        e=q*q*e+z*(1+min(e,d*q))
        yield e

def first_flip(m,d):
    assert m>=2
    lo,hi=0.,1.
    for _ in range(70):
        z=(lo+hi)/2
        q=1+d*z
        a=h=q*q+z
        for _ in range(2,m):
            if h>d*q:break
            h=h*a+z
        if h>d*q:hi=z
        else:lo=z
    return (lo+hi)/2

def pair_checks():
    for d in (2,3,5):
        for z in (F(1,100),F(1,4),F(1,2),F(1),F(2)):
            q=1+d*z
            f=[None,q]
            for n in range(2,41):
                vals={i:f[i]*f[n-i] for i in range(1,n//2+1)}
                choices=[i for i,v in vals.items() if v==min(vals.values())]
                if n%2 or n==2:assert choices==[1]
                else:
                    allowed=([2] if f[n-2]<d*q else [1] if f[n-2]>d*q else [1,2])
                    assert choices==allowed
                f.append(min(vals.values())+z*(d if n%2 else 1))
            assert f[2::2]==list(pair_moments(20,d,z))
    close(first_flip(2,2),(sqrt(17)-1)/8)
    actual=1000*first_flip(1000,2)
    limit=log(11/6)/5
    assert abs(actual/limit-1)<.005
    print('Pair DP checks passed. m=1000, scaled crossover and limit',actual,limit)

def key_group(matrices,d,zq,zk,*,exact=True,weights=None):
    """Inputs are weighted pre-scale score difference tables, one per head.
    zk is the per-coordinate variance of the key DIFFERENCE. Returns average
    scaled margin MSE and query/key factors in weighted coordinates.
    Multiply back by inverse square roots of the row populations for deployment.
    A numerically rank-infeasible exact group has infinite cost.
    """
    if d<1 or min(zq,zk)<=0 or not matrices:raise ValueError('positive d and variances required')
    w=np.ones(len(matrices)) if weights is None else np.asarray(weights,float)
    if w.shape!=(len(matrices),) or min(w)<=0:raise ValueError('positive head weights required')
    w=w/w.sum()
    target=np.vstack([sqrt(v)*a for a,v in zip(matrices,w)])
    U,s,Vt=np.linalg.svd(target,full_matrices=False)
    tol=s[0]*max(target.shape)*np.finfo(s.dtype).eps
    if exact and np.sum(s>tol)>d:return np.inf,None,None
    stretch=sqrt(zq*zk)
    b=s[:d] if exact else np.maximum(s[:d]-stretch,0.)
    n=len(b)
    q=np.zeros((len(target),d))
    k=np.zeros((target.shape[1],d))
    q[:,:n]=U[:,:n]*np.sqrt(b)*(zq/zk)**.25
    k[:,:n]=Vt[:n].T*np.sqrt(b)*(zk/zq)**.25
    qs=[a/sqrt(v) for a,v in zip(np.split(q,np.cumsum(list(map(len,matrices)))[:-1]),w)]
    loss=(np.sum(s*s)-np.sum(s[:n]**2)+np.sum((s[:n]-b)**2)+2*stretch*np.sum(b))/d+zq*zk
    return loss,qs,k

def best_groups(matrices,d,zq,zk,group_size,*,exact=True):
    """Equal head weights, fixed group size. Exhaustive subset DP for small H."""
    H=len(matrices)
    if group_size<1 or not H or H%group_size:raise ValueError('require complete groups')
    @cache
    def cost(G):
        return key_group([matrices[i] for i in G],d,zq,zk,exact=exact)[0]*len(G)/H
    @cache
    def rec(S):
        if not S:return 0.,()
        def options():
            for rest in combinations(S[1:],group_size-1):
                G=(S[0],)+rest
                v,groups=rec(tuple(i for i in S if i not in G))
                yield cost(G)+v,(G,)+groups
        return min(options())
    loss,groups=rec(tuple(range(H)))
    return loss,(groups if np.isfinite(loss) else None)

def key_checks():
    A,B=np.diag([3.,1.]),np.diag([1.,3.])
    heads=[A,-A,B,-B]
    cost,plan=best_groups(heads,2,1.,1.,2)
    close(cost,5)
    assert plan==((0,1),(2,3))
    for j in (1,2,3):
        mats=[A,heads[j]]
        value,qs,k=key_group(mats,2,1.,1.)
        close(value-5,0 if j==1 else 2*sqrt(5)-4)
        direct=[]
        for h,i,col in product(range(2),repeat=3):
            for signs in product([-1.,1.],repeat=4):
                x=qs[h][i]*sqrt(2)+signs[:2]
                y=k[col]*sqrt(2)+signs[2:]
                direct.append((x@y-2*mats[h][i,col])**2/2)
        close(np.mean(direct),value)
    rng=np.random.default_rng(29)
    for d,zq,zk in product((1,2,4),(.1,1.),(.4,1.)):
        for mats in ([A,-A],[np.ones((1,2)),np.ones((3,2))],
                     [rng.normal(size=(i,3)) for i in (3,4)]):
            for exact in (True,False):
                w=[.2,.8]
                M=np.vstack([sqrt(v)*t for t,v in zip(mats,w)])
                s=np.linalg.svd(M,compute_uv=False)
                loss,qs,k=key_group(mats,d,zq,zk,exact=exact,weights=w)
                if exact and np.linalg.matrix_rank(M)>d:
                    assert np.isinf(loss)
                    continue
                q=np.vstack([sqrt(v)*t for t,v in zip(qs,w)])
                if exact:close(q@k.T,M)
                close((np.sum((q@k.T-M)**2)+zk*np.sum(q*q)+zq*np.sum(k*k))/d+zq*zk,loss)
                close(zk*q.T@q,zq*k.T@k)
                if exact:
                    close(loss,zq*zk+2*sqrt(zq*zk)*np.sum(s)/d)
                    close((k@k.T)@(k@k.T)*zq/zk,M.T@M)
                else:
                    close(loss,zq*zk+(np.sum(s*s)-np.sum(np.maximum(s[:d]-sqrt(zq*zk),0)**2))/d)
    print('Key sharing, exact feasibility and noisy approximation passed. Pairing',plan)

def arms_check():
    # 0 is the centre. There are three paths 0-a-b.
    V=tuple(range(7))
    g=np.zeros((7,7),int)
    for a in (1,3,5):
        g[a,0]=g[0,a]=g[a,a+1]=g[a+1,a]=1
    ranks={S:2**binary_rank(g[np.ix_(S,tuple(i for i in V if i not in S))])
           for n in range(1,7) for S in combinations(V,n)}
    @cache
    def width(t):
        if isinstance(t,int):return ranks[(t,)]
        return max(ranks.get(leafset(t),0),width(t[0]),width(t[1]))
    assert len(trees(V))==10395
    for z in (F(1,1000),F(10)):
        all_scores=[(direct(t,ranks,z)-1,width(t)) for t in trees(V)]
        opt=[]
        for cap in (2,4,8):
            best=min(v for v,w in all_scores if w<=cap)
            assert best_tree(V,ranks,z,cap)[0]==best
            opt.append(best)
        if z<1:assert opt[0]==opt[1]==opt[2]
        else:assert opt[0]>opt[1]
    for length in range(6,51):
        B=1+F(2,length)
        lower=(1+B**-1-B**-length)**2
        upper=1+B**-1-B**(-3*length)+B**-length-B**(1-2*length)
        assert lower>F(9,4)>upper
    print('Three arms, 10395 trees at two variances and bounds for lengths 6 to 50 passed')

if __name__=='__main__':
    audit()
    arms_check()
    rotation()
    graph_checks()
    pair_checks()
    key_checks()
