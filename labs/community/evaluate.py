"""Frozen sparse groups, TV transfer and the released necessity and sufficiency protocol."""
from pathlib import Path
from collections import defaultdict
import json,os,math,time
import numpy as np, torch as t
from experiment import Tail,batches,D,LO,HI,K,tvlog

def banks():
    graph=json.loads(Path('graph.json').read_text())
    score=np.load('fit.npz')['scores'][3]
    hubs=set(graph['hubs'])
    order=[list(l*D+np.argsort(-s,kind='stable')) for l,s in enumerate(score)]
    order=[[int(x) for x in v if x not in hubs] for v in order]
    def relabel(c):
        ans=[]
        for l in range(HI-LO):
            ans+=order[l][:sum(x//D==l for x in c)]
        assert len(ans)==len(c)
        return ans
    gr=graph['groups']
    paper=[i for i,r in enumerate(gr) if any(32<=g<=1024 for g in r['gamma'])]
    shortlist=list(range(min(12,len(gr))))
    candidates=list(dict.fromkeys(shortlist+paper))
    sets={}
    for i in candidates:
        c=gr[i]['members']
        sets['c'+str(i)]=c
        sets['p'+str(i)]=relabel(c)
    for k in ['paired','pooled']:sets[k]=graph['fixed'][k]
    banks={name+'_'+k:[prefix+str(i) for i in indices]
           for name,indices in [('short',shortlist),('paper',paper)]
           for k,prefix in [('cpm','c'),('matched','p')]}
    return graph['fixed'],sets,banks,sorted(hubs)

def make_group(group):
    g=defaultdict(list)
    for x in group:g[x//D].append(x%D)
    return dict(sorted(g.items()))

def repeated(m,ix):
    kv=m.prefix.kv
    class Block:
        def update(self,k,v,i,*a,**kw):
            old=kv.layers[i]
            return tuple(t.cat((x.index_select(0,ix),y),dim=2) for x,y in ((old.keys,k),(old.values,v)))
    return Block()

def kl(a,b):
    return (a.exp()*(a-b)).sum(-1).clamp_min(0)

@t.no_grad()
def intervene(m,group,which):
    # The replacement is simultaneous in the intervention graph. Later sites use clean donor values.
    ng=len(m.ix)
    dev=m.h.device
    norm=t.zeros(ng,device=dev)
    if isinstance(group,str):
        assert group=='all'
        mask=t.ones((1,HI-LO,D),dtype=t.bool,device=dev)
    elif isinstance(group,t.Tensor):
        mask=t.zeros((ng,(HI-LO)*D),dtype=t.bool,device=dev).scatter_(1,group,True).view(ng,HI-LO,D)
    else:
        mask=t.zeros((HI-LO)*D,dtype=t.bool,device=dev)
        mask[group]=True
        mask=mask.view(1,HI-LO,D)
    val=m.act[which]
    def edit(l,h):
        out=t.where(mask[:,l:l+1,:],val[:,l:l+1,:],h)
        norm.add_((out.float()-h.float()).square().sum((-1,-2)))
        return out
    out=m.step(edit).log_softmax(-1)
    ans={'norm':norm.sqrt(),'top':out.argmax(-1),'oldKL':kl(m.clean,out)}
    for name,other in (('old',m.ix),('address',m.ix^1),('table',m.ix^2),('donor',m.donor),('sham',m.sham)):
        ans[name+'TV']=tvlog(m.clean[other],out)
    return ans

def arr(x):
    return x.detach().cpu().numpy()

def natural(m,w):
    ans=t.tensor([r for a in w for r in a['answers']],device=m.h.device)
    assert (ans==ans[m.sham]).all()
    assert (ans!=ans[m.donor]).all()
    ref={'ans':ans,'winner':m.win,'tie':(m.clean==m.clean.max(1,keepdim=True).values).sum(1)>1}
    for n in (1,2,3,5):ref['distance'+str(n)]=tvlog(m.clean,m.clean[m.ix^n])
    ref['tag']=t.tensor([a['index'] for a in w for _ in range(8)],device=m.h.device)
    ref['row']=m.ix%8
    return ref

def save_tensor_dict(path,body):
    tmp=path.with_suffix('.part.npz')
    np.savez_compressed(tmp,**{k:np.concatenate(v) for k,v in body.items()})
    os.replace(tmp,path)

def test_groups(m,hubs,groups,include_large=True,min_hits=2):
    """One block of prompts. Deduplicate interventions with identical prompt and masks.
    An intervention key stores kind, intervention layers, and sparse neuron IDs.
    """
    dev=m.h.device
    n=len(m.ix)
    baseline=m.clean
    attrib=arr(m.top).astype(int)+D*np.arange(HI-LO)[None,:,None]
    attrib=[set(r.ravel().tolist()) for r in attrib]
    hubmap=make_group(hubs)
    mask_by_group={key:make_group(c) for key,c in groups.items()}
    def interventions(tasks):
        # Keys are (row, type, layers, members). A type 0 drops members, type 1 keeps members and hubs.
        todo=list(dict.fromkeys(tasks))
        for ii in range(0,len(todo),n):
            batch=todo[ii:ii+n]
            size=len(batch)
            batch+=batch[-1:]*(n-size)
            ix=t.tensor([r[0] for r in batch],device=dev)
            pre=m.h
            cache=m.prefix
            codes=defaultdict(list);units=defaultdict(list)
            for k,(r,mode,layers,members) in enumerate(batch):
                if mode:
                    for l in layers:
                        codes[l].append(k)
                        units[l].extend((k,u,True) for u in hubmap.get(l,[]))
                for x in members: units[x//D].append((k,x%D,bool(mode)))
            selectors={}
            for l in set(units)|set(codes):
                # Each mask differs for each row. Only small boolean maps are transferred.
                v=np.ones((n,1,D),np.bool_)
                if codes[l]:v[codes[l]]=False
                for k,u,keep in units[l]:v[k,0,u]=keep
                selectors[l]=t.from_numpy(v).to(dev)
            def apply(l,h):
                if l not in selectors:return h
                return h*selectors[l]
            try:
                m.h=pre.index_select(0,ix)
                m.prefix=repeated(m,ix)
                out=m.step(apply).log_softmax(-1)
                values=arr(kl(baseline.index_select(0,ix),out))
                for key,val in zip(batch[:size],values[:size]): recorded[key]=float(val)
            finally:
                m.h=pre;m.prefix=cache
    recorded={}
    def key(r,mode,ll,c):
        return (r,mode,tuple(ll) if mode else (),tuple(c))
    first={}
    out={}
    rownames=list(groups)
    for i,c in groups.items():
        cc=set(c);by=mask_by_group[i]
        for j,a in enumerate(attrib):
            if len(cc&a)>=min_hits:
                first[i,j]=key(j,0,(),c)
    interventions([key(i,0,(),()) for i in range(n)]+list(first.values()))
    null_max=max(recorded[key(i,0,(),())] for i in range(n))
    assert null_max<1e-5, null_max
    todo=[]
    cases=[]
    for (i,j),base in first.items():
        need=recorded[base]
        if need<.7:continue
        by=mask_by_group[i]
        L=list(by)
        for a in range(len(L)):
            for b in range(a,len(L)):
                if i in ('pooled','paired') and not include_large and (a!=0 or b!=len(L)-1):
                    continue
                span=L[a:b+1]
                c=[l*D+u for l in span for u in by[l]]
                local=key(j,0,span,c)
                on=key(j,1,span,c)
                off=key(j,1,span,[])
                if a==0 and b==len(L)-1:local=base
                cases.append((i,j,a,b,need,local,on,off))
                for z in (off,on,local):
                    if z not in recorded:todo.append(z)
    interventions(todo)
    for i in groups:
        assigned=np.zeros(n,np.int16);drop=np.full(n,-1,np.float32)
        width=np.zeros(n,np.int16);full=np.zeros(n,np.int16)
        for j in range(n):
            if (i,j) in first:
                assigned[j]=1;drop[j]=recorded[first[i,j]]
        out[i]=[assigned,drop,width,full]
    rows=[]
    for i,j,a,b,need,local,on,off in cases:
        l,y,z=recorded[local],recorded[on],recorded[off]
        good=l>=.7 and y<=.2 and z>=.7
        rows.append([rownames.index(i),j,a,b,need,l,y,z])
        if good:
            out[i][2][j]=max(out[i][2][j],b-a+1)
            if b-a+1==len(mask_by_group[i]):out[i][3][j]=1
    return out,rows,len(recorded)

def evaluate(model,worlds,say):
    fixed,groups,bk,hubs=banks()
    meta={'fixed':fixed,'groups':groups,'banks':bk,'hubs':hubs}
    Path('banks.json').write_text(json.dumps(meta))
    say('bank counts',{k:len(v) for k,v in bk.items()})
    shortlist={i:groups[i] for i in bk['short_cpm']}
    select={}
    for split in ['choose','entry','slots']:
        if Path(split+'.npz').exists() and Path('continue.flag').exists():
            if split=='choose': select=json.loads(Path('selected.json').read_text())
            say('resume after',split)
            continue
        body=defaultdict(list);tests=[];nint=0
        for b,(w,x) in enumerate(batches(worlds,split)):
            if b==0:say('begin',split,x.shape)
            m=Tail(model,x)
            try:
                m.measure()
                with t.no_grad():
                    if split=='choose':
                        for key,g in shortlist.items():
                            a=intervene(m,g,m.donor)
                            body[key].append(arr(a['donorTV']))
                    else:
                        for k,y in natural(m,w).items():body[k].append(arr(y))
                        candidates=dict(fixed)
                        if select:candidates['best']=shortlist[select['best']]
                        candidates['all']='all'
                        delta=m.paired.flatten(1).clone()
                        delta[:,hubs]=-t.inf
                        candidates['adaptive']=delta.topk(K,dim=1).indices
                        for i,c in candidates.items():
                            for k,src in [('swap',m.donor),('control',m.sham)]:
                                ans=intervene(m,c,src)
                                for name,val in ans.items():
                                    body[i+'_'+k+'_'+name].append(arr(val))
                        data,spans,n=test_groups(m,hubs,groups,include_large=not Path('limit_128_to_full').exists())
                        for i,records in data.items():
                            for name,v in zip(('assigned','drop','width','full'),records):body['ns_'+i+'_'+name].append(v)
                        nint+=n
                        for row in spans:row[1]+=b*len(m.ix)
                        tests.extend(spans)
            finally:
                m.close()
            del m
            if b%2==0:say(split,'batch',b+1,'span rows',len(tests),'native interventions incl self',nint,'peak GB',round(t.cuda.max_memory_allocated()/1e9,2))
        if split=='choose':
            if shortlist:
                avg={k:float(np.concatenate(v).mean()) for k,v in body.items()}
                select={'best':min(avg,key=avg.get),'calibration':avg}
            Path('selected.json').write_text(json.dumps(select))
        else:
            np.save(split+'_spans.npy',np.array(tests,dtype=np.float64).reshape(-1,8))
        save_tensor_dict(Path(split+'.npz'),body)
        say('saved',split)
    say('completed evaluation')
