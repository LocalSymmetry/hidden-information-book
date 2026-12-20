"""Exact tree test for binary ports. No dependency outside Python 3.10+.
Cores map tuples of bits to integers. Ports with one occurrence are external.
The solver is intended for transparent verification. It uses exact sparse elimination.
"""
from itertools import product
from fractions import Fraction as Q
import random
def bits(d):return product((0,1),repeat=d)
def flat_gram(t,i):
    d=len(next(iter(t)))
    a,b=([t[s[:i]+(j,)+s[i:]] for s in bits(d-1)] for j in range(2))
    return sum(x*x for x in a)*sum(y*y for y in b)-sum(x*y for x,y in zip(a,b))**2
def solve(nodes,force_internal_symmetric=False):
    ports={}
    for k,(legs,t) in enumerate(nodes):
        # No terminal core without an external leg. Every edge separates open ports.
        assert len(legs)>=2
        assert len(set(legs))==len(legs) and all(flat_gram(t,i)>0 for i in range(len(legs)))
        for l in legs:ports.setdefault(l,[]).append(k)
    assert all(len(v) in (1,2) for v in ports.values())
    assert sum(len(v)==2 for v in ports.values())==len(nodes)-1
    assert sum(len(v)==1 for v in ports.values())>=3
    reached={0}
    for _ in nodes:
        for v in ports.values():
            if reached.intersection(v):reached.update(v)
    assert len(reached)==len(nodes)
    # Use the transpose at the opposite end. External variables are symmetric.
    indexes={}
    def var(k,l,i,j):
        if len(ports[l])==1 or force_internal_symmetric:i,j=sorted((i,j))
        elif k!=ports[l][0]:i,j=j,i
        return indexes.setdefault((l,i,j),len(indexes))
    piv={}
    def reduce_row(row):
        while row:
            a=min(row);b=Q(row[a])
            if a not in piv:
                piv[a]={j:t/b for j,t in row.items()};return
            for v,c in piv[a].items():
                q=row.get(v,0)-b*c
                if q:row[v]=q
                elif v in row:del row[v]
    for k,(legs,t) in enumerate(nodes):
        for s in bits(len(legs)):
            for j in range(1,len(legs)):
                row={}
                for i,sign in [(0,1),(j,-1)]:
                    for b in (0,1):
                        p=var(k,legs[i],s[i],b)
                        row[p]=row.get(p,0)+sign*t[s[:i]+(b,)+s[i+1:]]
                reduce_row({p:c for p,c in row.items() if c})
    free=sorted(set(indexes.values())-piv.keys())
    # Nullspace dimension equals number of global orthogonal summands.
    def generators():
        for a in free:
            w={b:int(b==a) for b in free}
            for b in sorted(piv,reverse=True):
                w[b]=-sum(v*w[i] for i,v in piv[b].items() if i!=b)
            yield {key:w[v] for key,v in indexes.items()}
    return len(free),len(indexes),generators
def contract(nodes):
    # Direct small reference calculation. Never called on the large examples.
    legs,t=nodes[0]
    for m,u in nodes[1:]:
        z,=set(legs)&set(m)
        l=tuple(a for a in legs+m if a!=z)
        def val(s):
            p=dict(zip(l,s))
            def pair(b):
                p[z]=b
                return t[tuple(p[a] for a in legs)]*u[tuple(p[a] for a in m)]
            return pair(0)+pair(1)
        t={s:val(s) for s in bits(len(l))};legs=l
    return [(legs,t)]
def copy_chain(n,mode=0):
    # mode 0 = copy, 1 = nonorthogonal cancelling gauges, 2 = unmatched shear.
    assert n>=2
    cores=[]
    for k in range(n):
        p=(('h',k),('y',k),('h',k+1))
        t={s:int(len(set(s))==1) for s in bits(3)}
        if mode and k==0:t[0,0,1]=1
        if mode==1 and k==1:t[0,1,1]=-1
        cores.append((p,t))
    return cores
def check():
    rng=random.Random(375)
    for n in (2,3,4):
        for mode in range(3):
            c=copy_chain(n,mode)
            assert solve(c)[0]==solve(contract(c))[0]==(1 if mode==2 else 2)
            if mode==1:
                assert contract(c)==contract(copy_chain(n,0))
                assert solve(c,True)[0]==1
    for _ in range(36):
        c=copy_chain(rng.choice([2,3,4]))
        for _,t in c:
            while True:
                for s in t:t[s]=rng.randint(-2,2)
                if all(flat_gram(t,i)>0 for i in range(3)):break
        assert solve(c)[0]==solve(contract(c))[0]
    print('45 exact comparisons with direct expansion passed')
    for mode in (0,1,2):
        k,m,_=solve(copy_chain(98,mode))
        assert k==(1 if mode==2 else 2)
        print('100 binary external legs,',m,'unknowns, mode',mode,'blocks',k)
if __name__=='__main__':check()
