import numpy as np, json
from pathlib import Path
from score import arr,pc,arg,route,delta,boot
from data import dest
d,r,path=arr('test')
x,u,y=path.T
n=len(r);ix=np.arange(n);m=d['route'].astype(float); out={}
def rev(m):
    t=m.swapaxes(-2,-1)
    return t/t.sum(-1,keepdims=True)
def summaries(raw,answers):
    out={}
    for k in raw:
        hit=raw[k]==answers
        out[k]=dict(correct=int(hit.sum()),n=len(hit))
    return out
def cutinfo(d):
    base,same,db,da,diag=arg(d).T
    assert np.array_equal(same,base),np.sum(same!=base)
    counts=[int((diag==y[ix^h]).sum()) for h in [2,3,0,1]]
    both=(base==y)&(base[ix^3]==y[ix^3])
    return dict(counts=counts+[n-sum(counts)],correct=int((base==y).sum()),control_B=int((db==y).sum()),control_A=int((da==y[ix^2]).sum()),replay_max=float(abs(d[:,0]-d[:,1]).max()),both_n=int(both.sum()),cross_solved=int((both&(diag==y[ix^2])).sum()),cross_vs_unchanged=delta(diag==y[ix^2],same==y[ix^2]))
def full(m):
    return np.matmul(m[:,0],m[:,1])
def handoff():
    for i in (0,1):
        f=Path(f'events{i}.npz')
        if not f.exists():continue
        dat=np.load(f)
        paths=np.array([dest(z) for z in json.loads(Path('events.json').read_text())])
        s,u,target=paths.T
        results={'as_trained':route(dat['route'],s),'transpose_each':route(rev(dat['route']),s),'direct':arg(dat['direct']),'split':arg(dat['split0'])}
        out['reverse' if i else 'active']=summaries(results,target)
if Path('weights.npz').exists():
    z=np.load('weights.npz')
    att=z['att'].astype(float);v=z['values']
    assert np.max(abs(att@np.eye(8)[v]-m))<1e-4
    a=att[ix,0,x]
    b=m[:,1]
    def slot(ids):return ((v[:,0,1::2]==ids[:,None]).argmax(-1))*2+1
    idx=slot(u);nextu=(u+1)%8;sw=slot(nextu);other=slot((u+2)%8)
    def trade(left,right):
        z=a.copy()
        z[ix,left],z[ix,right]=a[ix,right],a[ix,left]
        return np.einsum('bi,bij,bjk->bk',z,np.eye(8)[v[:,0]],b)
    z=trade(idx,sw)
    expected=np.array([row['maps'][1][v] for row,v in zip(r,nextu)])
    p0=trade(idx,idx)
    delta_model=(a[ix,idx]-a[ix,sw])[:,None]*(b[ix,nextu]-b[ix,u])
    residual=abs(delta_model-(z-p0)).max()
    assert residual<1e-10
    out['key_test']=dict(median=float(np.median(a[ix,idx])),min=float(np.min(a[ix,idx])),mass_top1=int((arg(a)==idx).sum()),exchange=int((arg(z)==expected).sum()),control=int((arg(trade(sw,other))==y).sum()),max_residual=float(residual))
    np.savez_compressed('illustration.npz',att=a,labels=v[:,0],site=idx,exchange=sw,before=p0,after=z)
all_ends=np.arange(8)[None,:]
targets=np.array([np.argsort(np.array(z['maps'][1])[z['maps'][0]]) for z in r])
out['inverse']={'correct':int((arg(full(rev(m[:,::-1])))==targets).sum()),'unchanged':int((arg(full(m))==targets).sum()),'n':n*8}
if Path('chat.npz').exists():
    q=np.load('chat.npz')
    out['raw_full']=cutinfo(q['raw'])
    out['chat_full']=cutinfo(q['direct'])
    split=arg(q['split0'])==y
    out['chat_split']=dict(first=int((arg(q['first'])==u).sum()),correct=int(split.sum()),cross=int((arg(q['split3'])==y[ix^2]).sum()),diff=delta(route(m,x)==y,split))
    out['chat_direct_vs_route']=delta(route(m,x)==y,arg(q['direct'][:,0])==y)
    out['raw_full_vs_cached']=int((arg(q['raw'][:,0])!=arg(d['direct'])).sum())
handoff()
print(json.dumps(out))
Path('extra_scores.json').write_text(json.dumps(out,indent=2))
