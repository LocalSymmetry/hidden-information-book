"""Match the final-position community tests on held-out 64-token prose contexts."""
import os,json,math,random,hashlib,time
from pathlib import Path
import torch as t
import numpy as np
from experiment import Tail,LO,HI,D
from evaluate import test_groups,arr,save_tensor_dict
from collections import defaultdict

def contexts(tk):
    path=Path(os.environ['WIKI_JSON'])
    blob=path.read_bytes()
    docs=json.loads(blob.decode('utf8'))['articles']
    assert len(docs)>=57
    rng=random.Random(91403)
    ids=list(range(len(docs)));rng.shuffle(ids)
    found=set();out=[];manifest=[]
    for pool,n in ((ids[:41],1536),(ids[41:57],512)):
        candidates=[]
        for tag in pool:
            tokens=tk.encode(docs[tag]['text'],add_special_tokens=False)
            for pos in range(0,len(tokens)-63,64):
                row=tokens[pos:pos+64]
                candidates.append((tag,pos,row))
        rng.shuffle(candidates)
        samples=[]
        for tag,pos,row in candidates:
            grams={tuple(row[i:i+12]) for i in range(53)}
            if grams&found:continue
            found.update(grams)
            samples.append((tag,pos,row))
            if len(samples)==n:break
        samples=samples[:len(samples)//32*32]
        assert len(samples)>=32
        out.append(samples)
        manifest.append([(a,b) for a,b,_ in samples])
    data=dict(archive=hashlib.sha256(blob).hexdigest(),doc_ids=ids,offsets=manifest)
    Path('wiki_split.json').write_text(json.dumps(data))
    return out

def attr(m):
    m.capture=True
    m.h=m.h.detach().requires_grad_(True)
    with t.enable_grad():
        logits=m.step()
        lp=logits.log_softmax(-1)
        peak,w=lp.max(-1)
        grad=t.autograd.grad(peak.sum(),m.refs)
    m.capture=False
    m.h=m.h.detach()
    m.clean=lp.detach()
    m.win=w.detach()
    a=t.cat([z.detach() for z in m.refs],dim=1).float()
    m.refs=[]
    score=a*t.cat(grad,dim=1).float()
    m.top=score.abs().topk(5,dim=-1).indices
    return score

def natural_banks(g,train):
    paper=[j for j,c in enumerate(g['groups']) if any(32<=v<=1024 for v in c['gamma'])]
    short=list(range(min(12,len(g['groups']))))
    sets={}
    layers=HI-LO
    gid=(train['top'].astype(np.int32)+np.arange(layers)[None,:,None]*D).reshape(len(train['top']),-1)
    hubs=set(g['hubs'])
    z=train['mass'].reshape(gid.shape)
    checks={}
    for i in dict.fromkeys(short+paper):
        group=g['groups'][i]['members']
        sets['c'+str(i)]=group
        active=(np.isin(gid,group).sum(axis=1)>=2)
        assert active.sum()==g['groups'][i]['matches']
        for k,v in [('s',np.maximum(z,0)),('a',abs(z))]:
            total=np.bincount(gid[active].ravel(),weights=v[active].ravel(),minlength=layers*D)
            orig=np.zeros(layers*D,dtype=bool)
            orig[group]=True
            if hubs:total[list(hubs)]=-np.inf
            chosen=[]
            for l in sorted({x//D for x in group}):
                need=sum(x//D==l for x in group)
                ind=l*D+np.arange(D)
                winners=np.lexsort((ind,~orig[ind],-total[ind]))[:need]
                chosen.extend(ind[winners].tolist())
            assert len(chosen)==len(group) and not hubs.intersection(chosen)
            assert sorted(x//D for x in chosen)==sorted(x//D for x in group)
            sets[k+str(i)]=sorted(chosen)
            checks[k+str(i)]=len(set(group)&set(chosen))
    banks={label+'_'+name:[prefix+str(i) for i in ids] for label,ids in [('short',short),('paper',paper)]
           for name,prefix in [('cpm','c'),('signed','s'),('absolute','a')]}
    return dict(groups=sets,banks=banks,hubs=g['hubs'],overlap=checks)

def chunks(data):
    for j in range(0,len(data),32):
        r=data[j:j+32]
        yield j,[d[0] for d in r],t.tensor([d[2] for d in r],device='cuda')

def natural_text(model,tk,say):
    if not os.environ.get('WIKI_JSON') and Path('wiki.source').exists():
        os.environ['WIKI_JSON']=Path('wiki.source').read_text().strip()
    train,test=contexts(tk)
    say('natural contexts',len(train),len(test))
    top=[]; vals=[]; avg=None
    if not Path('wiki_fit.npz').exists():
        for j,doc,x in chunks(train):
            m=Tail(model,x)
            try:
                sc=attr(m);top.append(arr(m.top).astype(np.int16))
                vals.append(arr(sc.gather(-1,m.top)))
                u=sc.abs().sum(0)
                avg=u if avg is None else avg+u
            finally:m.close()
            del m
            if j%256==0:say('natural discovery',j)
        sm=arr(avg)/len(train)
        np.savez('wiki_fit.part.npz',top=np.concatenate(top),mass=np.concatenate(vals),scores=np.stack([sm]*4),checks=[])
        os.replace('wiki_fit.part.npz','wiki_fit.npz')
    say('natural discovery complete')
    if not Path('wiki_graph.json').exists():
        for _ in range(600):
            if Path('wiki_graph.json').exists():break
            time.sleep(1)
    g=json.loads(Path('wiki_graph.json').read_text())
    meta=natural_banks(g,np.load('wiki_fit.npz'))
    Path('wiki_banks.json').write_text(json.dumps(meta))
    say('wiki banks',{k:len(v) for k,v in meta['banks'].items()})
    out=defaultdict(list); spans=[];count=0
    for j,doc,x in chunks(test):
        m=Tail(model,x)
        try:
            attr(m)
            out['doc'].append(np.asarray(doc))
            out['top'].append(arr(m.top).astype(np.int16))
            out['clean_peak'].append(arr(m.clean.max(-1).values.exp()))
            with t.no_grad():
                data,cases,n=test_groups(m,meta['hubs'],meta['groups'])
                count+=n
                for i,records in data.items():
                    for name,v in zip(('assigned','drop','width','full'),records):out['ns_'+i+'_'+name].append(v)
                for v in cases:v[1]+=j
                spans.extend(cases)
        finally:m.close()
        del m
        if j%64==0:say('natural evaluation',j,'span rows',len(spans),'interventions',count)
    np.save('wiki_spans.npy',np.asarray(spans,dtype=np.float64).reshape(-1,8))
    save_tensor_dict(Path('wiki.npz'),out)
    say('natural experiment complete')
