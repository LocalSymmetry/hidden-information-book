"""Small-window, local reproduction of the Goodfire cohort construction. CPU only."""
from pathlib import Path
from collections import defaultdict,deque
import numpy as np
import math, random, time, json, os
from numba import njit
D=9728
LOW=20

def report(*x): print(time.strftime('%H:%M:%S'),*x,flush=True)

@njit
def trade(src,r,seed,nv):
    np.random.seed(seed)
    x=src.copy()
    n,k=x.shape
    seen=np.zeros(nv,np.int32)
    used=np.zeros(nv,np.int32)
    pool=np.empty(2*k,np.int32)
    tag=0
    for sweep in range(r):
        perm=np.random.permutation(n)
        for row in range(n//2):
            a,b=perm[row],perm[row+n//2]
            tag+=1
            for j in range(k):seen[x[a,j]]=tag
            nc=0
            take=0
            for j in range(k):
                z=x[b,j]
                if seen[z]==tag:
                    used[z]=tag
                    x[b,nc]=z
                    nc+=1
                else:
                    pool[take]=z
                    take+=1
            for j in range(k):
                z=x[a,j]
                if used[z]!=tag:
                    pool[take]=z
                    take+=1
            for j in range(nc):x[a,j]=x[b,j]
            for j in range(take-1,0,-1):
                u=np.random.randint(0,j+1)
                pool[j],pool[u]=pool[u],pool[j]
            for j in range(nc,k):
                x[a,j]=pool[j-nc]
                x[b,j]=pool[k+j-2*nc]
    return x

@njit
def counts(x,inv,s):
    out=np.zeros((s,s),np.int32)
    for ii in range(len(x)):
        for j in range(x.shape[1]):
            u=inv[x[ii,j]]
            if u<0:continue
            for l in range(j):
                v=inv[x[ii,l]]
                if v>=0:out[min(u,v),max(u,v)]+=1
    return out

def tile(x,cross):
    x=x.astype(np.int32,copy=False)
    V=2*D if cross else D
    freq=np.bincount(x.ravel(),minlength=V)
    keys=np.flatnonzero(freq>=5)
    inv=np.full(V,-1,np.int32)
    inv[keys]=np.arange(len(keys))
    C=counts(x,inv,len(keys))
    ii,jj=np.where(C>=5)
    if cross:
        ok=(keys[ii]<D)&(keys[jj]>=D)
        ii,jj=ii[ok],jj[ok]
    if len(ii)==0:return []
    values=[]
    for seed in range(1,21):
        y=trade(x,20,seed,V)
        if seed==1:
            assert np.array_equal(np.bincount(y.ravel(),minlength=V),freq)
            assert np.all(np.diff(np.sort(y,axis=1),axis=1)>0)
        values.append(counts(y,inv,len(keys))[ii,jj])
    mean=np.mean(values,axis=0)
    z=(C[ii,jj]-mean)/np.maximum(np.std(values,axis=0),np.sqrt(np.maximum(.25,mean)))
    ok=z>=8
    return list(zip(keys[ii[ok]].tolist(),(keys[jj[ok]]%D).tolist(),z[ok].tolist()))

def partition(adj,gamma):
    """CPM Leiden local moving, within-group refinement and aggregation.
    Reference algorithm A.2 in Traag et al. This implements its own tie handling and RNG.
    """
    rng=random.Random(0)
    keys=sorted(adj)
    atoms={i:[i] for i in keys}
    label={i:i for i in keys}
    for level in range(60):
        keys=list(atoms)
        weights={i:len(atoms[i]) for i in keys}
        mass=defaultdict(int)
        for i in keys:mass[label[i]]+=weights[i]
        rng.shuffle(keys)
        active=set(keys)
        q=deque(keys)
        next_id=max(keys+list(label.values()))+1
        while q:
            u=q.popleft();active.remove(u)
            old=label[u];size=weights[u]
            link=defaultdict(float)
            for v,w in adj[u].items():link[label[v]]+=w
            mass[old]-=size
            best=old;best_score=link[old]-gamma*mass[old]*size
            if best_score < -1e-10:
                best=next_id;best_score=0
            for b,val in link.items():
                score=val-gamma*mass[b]*size
                if score>best_score+1e-10:best_score=score;best=b
            if best==next_id:next_id+=1
            label[u]=best;mass[best]+=size
            if best!=old:
                for v in adj[u]:
                    if v not in active and label[v]!=best:
                        q.append(v);active.add(v)
        clusters=defaultdict(list)
        for u in keys:clusters[label[u]].append(u)
        result=[tuple(sorted(x for u in group for x in atoms[u])) for group in clusters.values()]
        if len(clusters)==len(keys):break
        part={u:u for u in keys}
        for b,group in clusters.items():
            if len(group)<2:continue
            total=mass[b]
            out={u:sum(w for v,w in adj[u].items() if label[v]==b) for u in group}
            sizes={u:weights[u] for u in group}
            eligible=[u for u in group if out[u]>=gamma*sizes[u]*(total-sizes[u])]
            rng.shuffle(eligible)
            for u in eligible:
                if part[u]!=u or sizes[u]!=weights[u]:continue
                link=defaultdict(float)
                for v,w in adj[u].items():
                    if label[v]==b:link[part[v]]+=w
                choices=[(0.,u)]
                for a,w in link.items():
                    if a==u or out[a]<gamma*sizes[a]*(total-sizes[a]):continue
                    gain=w-gamma*sizes[u]*sizes[a]
                    if gain>=0:choices.append((gain,a))
                if len(choices)==1:continue
                best=max(v for v,a in choices)
                t=rng.choices([a for v,a in choices],weights=[math.exp((v-best)/.01) for v,a in choices])[0]
                if t==u:continue
                part[u]=t;sizes[t]+=sizes[u];out[t]+=out[u]-2*link[t]
        if len(set(part.values()))==len(keys):break
        nxt=defaultdict(list);groups={};edges=defaultdict(lambda:defaultdict(float))
        for u in keys:
            c=part[u];nxt[c].extend(atoms[u]);groups[c]=label[u]
            for v,w in adj[u].items():
                if c!=part[v]:edges[c][part[v]]+=w
        atoms,label,adj=nxt,groups,edges
    return [c for c in result if len(c)>1]

def build(data):
    top=data['top'].astype(int)
    rows,layers,k=top.shape
    assert layers==14 and k==5
    scores=data['scores'].reshape(4,-1)
    gids=(top+np.arange(layers)[None,:,None]*D).reshape(rows,-1)
    freq=np.bincount(gids.ravel(),minlength=layers*D)
    hubs=set(np.flatnonzero(freq>=.95*rows).tolist())
    adj=defaultdict(lambda:defaultdict(float))
    for i in range(layers):
        for j in range(i,layers):
            x=top[:,i] if j==i else np.column_stack([top[:,i],top[:,j]+D])
            for u,v,w in tile(x,i!=j):
                a=u+i*D;b=v+j*D
                adj[a][b]=adj[b][a]=w
        report("row",i+LOW,"nodes",len(adj),"edges",sum(map(len,adj.values()))//2)
    groups=defaultdict(list);numbers={}
    for g in (.25,.5,1,2,4,8,16,32,64,128,256,512,1024,2048,4096):
        if not adj:break
        cnt=0
        for c in partition(adj,g):
            if len(c)>128:continue
            u=tuple(x for x in c if x not in hubs)
            if len(u)>=2:groups[u].append(g);cnt+=1
        numbers[str(g)]=cnt
    report('grid counts',numbers)
    rankfreq=np.lexsort((np.arange(len(freq)),-scores[0],-freq))
    def remove(v):return [int(i) for i in v if i not in hubs]
    cands=[]
    for c in groups:
        inp=(np.isin(gids,c).sum(1)>=2).sum()
        cands.append((-int(inp),-float(scores[0,list(c)].sum()),c))
    cands.sort()
    ranks=remove(rankfreq)
    fixed=dict(frequency=ranks[:128])
    for label,s in zip(('attribution','absolute','signed','paired'),scores):
        fixed[label]=remove(np.argsort(-s,kind='stable'))[:128]
    pooled=[]
    for _,_,c in cands:
        pooled.extend(sorted(c,key=lambda k:(-freq[k],-scores[0,k],k)))
    fixed['pooled']=list(dict.fromkeys(pooled+ranks))[:128]
    prior=len(set(pooled))
    ref=fixed['paired']
    rng=np.random.default_rng(20261220)
    avail=rng.permutation(len(freq))
    fixed['random']=[]
    for l in range(layers):
        n=sum(i//D==l for i in ref)
        fixed['random'].extend(remove(avail[(avail//D)==l])[:n])
    assert all(len(set(v))==128 for v in fixed.values())
    report('union',prior,'hubs',len(hubs),'shortlist',[(-a,len(c)) for a,b,c in cands[:12]])
    return dict(hubs=sorted(hubs),groups=[dict(members=c,matches=-a,gamma=groups[c]) for a,b,c in cands],
                grid=numbers,nodes=len(adj),edges=sum(map(len,adj.values()))//2,pooled_used=min(prior,128),
                fixed=fixed,clean_replay=data['checks'].tolist(),lo=LOW,d=D)
def selfcheck():
    small=defaultdict(lambda:defaultdict(float))
    for a,b,c in ((0,1,10),(0,2,10),(1,2,10),(2,3,1),(3,4,9)):
        small[a][b]=small[b][a]=c
    assert set(partition(small,5))=={(0,1,2),(3,4)}
    assert not partition(small,20)
    x=np.array([[1,2,3],[1,3,4],[0,1,4],[0,1,2]],np.int32)
    y=trade(x,20,4,5)
    assert np.all(np.diff(np.sort(y,axis=1),axis=1)>0)
    assert np.array_equal(np.bincount(x.ravel()),np.bincount(y.ravel()))
    A=counts(y,np.arange(5,dtype=np.int32),5)
    M=np.eye(5)[y].sum(axis=1)
    assert np.array_equal(A,np.triu(M.T@M,k=1))
if __name__=='__main__':
    selfcheck()
    report('selfchecks passed')
    for _ in range(900):
        if Path('fit.npz').exists():break
        time.sleep(1)
    ans=build(np.load('fit.npz',allow_pickle=False))
    Path('graph.tmp').write_text(json.dumps(ans))
    os.replace('graph.tmp','graph.json')
