"""From table to shortest linear replacement. Python standard library, rational data.
Rows of the dictionary are labelled by arbitrary finite tuples. Values are vectors.
"""
from fractions import Fraction as F
from itertools import product,combinations
from math import prod
def sub(a,b):return tuple(F(x)-F(y) for x,y in zip(a,b))
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def mv(m,v):return tuple(dot(r,v) for r in m)
def plus(a,b):return tuple(x+y for x,y in zip(a,b))
def eye(n):return tuple(tuple(int(i==j) for i in range(n)) for j in range(n))
def transpose(a):return tuple(zip(*a))
def mm(a,b):return tuple(mv(transpose(b),row) for row in a)
def rank(cols):
    piv={}
    for x in cols:
        y=list(map(F,x))
        for i in range(len(y)):
            if not y[i]:continue
            if i in piv:
                a=y[i];y=[b-a*c for b,c in zip(y,piv[i])]
            else:
                piv[i]=[q/y[i] for q in y];break
    return len(piv)
def extend(cols,fresh):
    z=list(cols)
    for u in fresh:
        if rank(z+[u])>len(z):z.append(u)
    return z
def inverse(M):
    n=len(M)
    x=[list(map(F,r))+list(eye(n)[i]) for i,r in enumerate(M)]
    for i in range(n):
        j=next(j for j in range(i,n) if x[j][i])
        x[i],x[j]=x[j],x[i];a=x[i][i];x[i]=[e/a for e in x[i]]
        for j in range(n):
            if j!=i:
                a=x[j][i];x[j]=[b-a*c for b,c in zip(x[j],x[i])]
    return tuple(tuple(r[n:]) for r in x)
def factors(data):
    # Work on a COMPLETE grid. Anchor each fiber at its first encountered cell.
    k=len(next(iter(data)));m=len(next(iter(data.values())))
    assert data and all(len(x)==k and len(h)==m for x,h in data.items())
    assert prod(len({x[i] for x in data}) for i in range(k))==len(data)
    blocks=[]
    for i in range(k):
        seen={};rows=[]
        for x,h in data.items():
            key=x[:i]+x[i+1:]
            rows.append(sub(h,seen.setdefault(key,h)))
        blocks.append(extend([],rows))
    return blocks
def split(data,selected,budget=None):
    # M=I. Return rank, exact obstruction dimension, editor with least residual rank.
    U=factors(data);n=len(next(iter(data.values())))
    A=extend([], [v for i,b in enumerate(U) if i in selected for v in b])
    B=extend([], [v for i,b in enumerate(U) if i not in selected for v in b])
    C=extend(B,A)
    d=len(A)+len(B)-len(C)
    r=min(len(A)-d,budget if budget is not None else n)
    assert r>=0
    basis=transpose(extend(C,eye(n)));inv=inverse(basis)
    P=mm(tuple(tuple(x if len(B)<=i<len(B)+r else 0 for i,x in enumerate(row)) for row in basis),inv)
    assert mm(P,P)==P and rank(P)==r
    residual=rank([sub(mv(P,v),v) for v in A]+[mv(P,v) for v in B])
    assert residual==max(d,len(A)-r)
    return dict(left=len(A),right=len(B),common=d,editor_rank=r,error_rank=residual,P=P)
def partition(data):
    tags=[];cols=[];u=factors(data)
    for i,b in enumerate(u):
        for v in b:
            if rank(cols+[v])>len(cols):cols.append(v);tags.append(i)
    n=len(next(iter(data.values())))
    inv=inverse(transpose(extend(cols,eye(n))))
    components=[{i} for i in range(len(u))]
    for i,b in enumerate(u):
        for v in b:
            for x,j in zip(mv(inv,v),tags):
                if x:
                    a=next(c for c in components if i in c)
                    b2=next(c for c in components if j in c)
                    if a!=b2:a.update(b2);components.remove(b2)
    return components
def selftest():
    E=eye(4)
    for j in range(2):
        T={(x,y):E[x]+E[y]+((int(x==y),) if j else ()) for x,y in product(range(4),repeat=2)}
        for r in range(6):
            z=split(T,{0},r)
            assert z['common']==j and z['error_rank']==max(j,3+j-r)
            errs=[]
            for (x,y),(u,v) in product(T,repeat=2):
                a=T[x,y]
                new=plus(a,mv(z['P'],sub(T[u,v],a)))
                errs.append(sub(new,T[u,y]))
            assert rank(errs)==z['error_rank']
        assert len(partition(T))==2-j
        print('two facts, equality',bool(j),partition(T),z['left'],z['right'],z['common'])
    T={(a,b,c):(a+c,b+c) for a,b,c in product(range(2),repeat=3)}
    assert partition(T)==[{0,1,2}]
    assert all(rank(x+y)==2 for x,y in combinations(factors(T),2))
    print('three distinct lines',partition(T))
    for sign in [-1,1]:
        t={(0,0,0):1,(0,1,1):2,(1,0,1):3,(1,1,0):sign*6}
        gram=[]
        for i in range(3):
            a,b=[[t.get(v[:i]+(u,)+v[i:],0) for v in product(range(2),repeat=2)] for u in range(2)]
            gram.append((dot(a,a),dot(a,b),dot(b,b)))
        assert gram==[(5,0,45),(10,0,40),(37,0,13)]
        assert rank([(3,3),(6*sign,6)])==(1 if sign>0 else 2)
    for x,y,w,z,u in product(range(2),repeat=5):
        target=(x*z+y*z+w*z,4*y*z+2*z,u)
        for e in (F(1,4),F(1,32),F(1,512)):
            got=mv([(1,1,1),(0,4,0),(0,0,e)],(x*z-F(z,2)-u/e,y*z+F(z,2),w*z+u/e))
            assert sub(got,target)==(0,0,e*w*z)
    print('spectral and arithmetic examples passed')
if __name__=='__main__':selftest()
